from __future__ import annotations

import pickle
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from kriya.core import fine_tuning


class FakeTensor:
    def __init__(self, sequence_length=1):
        self.sequence_length = sequence_length

    def detach(self):
        return self

    def sum(self):
        return self

    def all(self):
        return self

    def to(self, _device):
        return self

    def clone(self):
        return FakeTensor(self.sequence_length)

    def __eq__(self, _other):
        return FakeTensor()

    def __ne__(self, _other):
        return FakeTensor()

    def __setitem__(self, _key, _value):
        return None

    def any(self):
        return self

    def item(self):
        return True

    def cpu(self):
        return self


class FakeLoss:
    def __init__(self, parameter):
        self.parameter = parameter

    def detach(self):
        return self

    def item(self):
        return 0.25

    def backward(self):
        self.parameter.grad = FakeTensor()


class FakeParameter:
    requires_grad = True

    def __init__(self):
        self.grad = None

    def detach(self):
        return FakeTensor()

    @staticmethod
    def numel():
        return 16


class FakeLinear:
    pass


class FakeModel:
    def __init__(self):
        self.config = SimpleNamespace(use_cache=True)
        self.parameter = FakeParameter()
        self.oom_once = False

    def named_modules(self):
        return [("model.q_proj", FakeLinear())]

    def parameters(self):
        return [self.parameter]

    def to(self, _device):
        return self

    def train(self):
        return None

    def __call__(self, **kwargs):
        input_ids = kwargs.get("input_ids")
        if self.oom_once and getattr(input_ids, "sequence_length", 0) > 32:
            self.oom_once = False
            raise RuntimeError("CUDA out of memory")
        return SimpleNamespace(loss=FakeLoss(self.parameter))

    def save_pretrained(self, destination, *, safe_serialization):
        assert safe_serialization is True
        folder = Path(destination)
        (folder / "adapter_config.json").write_text('{"r":4}', encoding="utf-8")
        (folder / "adapter_model.safetensors").write_bytes(b"adapter-weights")


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    pad_token = None

    def __call__(self, *_args, **kwargs):
        sequence_length = kwargs.get("max_length", 1)
        return {
            "input_ids": FakeTensor(sequence_length),
            "attention_mask": FakeTensor(sequence_length),
        }

    def save_pretrained(self, destination):
        (Path(destination) / "tokenizer.json").write_text("{}", encoding="utf-8")


class FakeOptimizer:
    def __init__(self, _parameters, *, lr):
        self.learning_rate = lr
        self.param_groups = [{"lr": lr}]

    def zero_grad(self, **_kwargs):
        return None

    def step(self):
        return None

    def state_dict(self):
        return {"state": {}, "param_groups": [{"lr": self.param_groups[0]["lr"]}]}

    def load_state_dict(self, state):
        groups = state.get("param_groups")
        if isinstance(groups, list) and groups and isinstance(groups[0], dict):
            self.param_groups[0]["lr"] = groups[0].get("lr", self.learning_rate)


class FakeDevice:
    def __init__(self, name):
        self.type = name

    def __str__(self):
        return self.type


class FakeCuda:
    @staticmethod
    def is_available():
        return False

    @staticmethod
    def device_count():
        return 0

    @staticmethod
    def manual_seed_all(_seed):
        return None


class FakeTorch(ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.nn = SimpleNamespace(
            Linear=FakeLinear,
            utils=SimpleNamespace(clip_grad_norm_=lambda *_args, **_kwargs: FakeTensor()),
        )
        self.optim = SimpleNamespace(AdamW=FakeOptimizer)
        self.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
        self.cuda = FakeCuda()

    @staticmethod
    def device(name):
        return FakeDevice(name)

    @staticmethod
    def manual_seed(_seed):
        return None

    @staticmethod
    def ones_like(_tensor):
        return FakeTensor()

    @staticmethod
    def isfinite(_tensor):
        return FakeTensor()

    @staticmethod
    def get_rng_state():
        return FakeTensor()

    @staticmethod
    def set_rng_state(_state):
        return None

    @staticmethod
    def save(payload, destination):
        with Path(destination).open("wb") as stream:
            pickle.dump(payload, stream)

    @staticmethod
    def load(stream, *, map_location, weights_only):
        assert map_location == "cpu"
        assert weights_only is True
        return pickle.load(stream)


class FakePeftModel:
    @staticmethod
    def from_pretrained(model, checkpoint, *, is_trainable, local_files_only):
        assert Path(checkpoint).is_dir()
        assert is_trainable is True
        assert local_files_only is True
        return model


class FakeAutoModel:
    @staticmethod
    def from_pretrained(_model_path, *, local_files_only, trust_remote_code):
        assert local_files_only is True
        assert trust_remote_code is False
        return FakeModel()


class FakeAutoTokenizer:
    @staticmethod
    def from_pretrained(_model_path, *, local_files_only, trust_remote_code):
        assert local_files_only is True
        assert trust_remote_code is False
        return FakeTokenizer()


def _install_training_stubs(monkeypatch):
    torch = FakeTorch()
    peft = ModuleType("peft")
    peft.LoraConfig = lambda **kwargs: kwargs
    peft.PeftModel = FakePeftModel
    peft.TaskType = SimpleNamespace(CAUSAL_LM="CAUSAL_LM")
    peft.get_peft_model = lambda model, _config: model
    transformers = ModuleType("transformers")
    transformers.AutoModelForCausalLM = FakeAutoModel
    transformers.AutoTokenizer = FakeAutoTokenizer
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return torch


def test_local_training_resumes_verified_adapter_optimizer_and_sampling_state(tmp_path, monkeypatch):
    _install_training_stubs(monkeypatch)
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text":"hello"}\n', encoding="utf-8")
    output = tmp_path / "adapter"
    config = {
        "model_path": str(model_dir),
        "dataset_path": str(dataset),
        "output_dir": str(output),
        "text_field": "text",
        "max_steps": 4,
        "sequence_length": 64,
        "learning_rate": 0.0001,
        "lora_rank": 4,
        "checkpoint_interval": 2,
        "output_policy": "new",
    }
    validated = fine_tuning.validate_config(config)

    def stop_after_first_checkpoint(step, _loss):
        if step == 2:
            raise fine_tuning.FineTuningCancelledError("test interruption")

    with pytest.raises(fine_tuning.FineTuningCancelledError, match="test interruption"):
        fine_tuning._run_transformers(validated, stop_after_first_checkpoint)

    from kriya.core.fine_tuning_checkpoints import latest_checkpoint

    checkpoint, state = latest_checkpoint(output)
    assert checkpoint.name == "checkpoint-000002"
    assert state["completed_steps"] == 2

    resume_config = {**config, "output_policy": "resume"}
    resumed = fine_tuning.validate_config(resume_config)
    observed_steps = []
    result = fine_tuning._run_transformers(
        resumed,
        lambda step, _loss: observed_steps.append(step),
        begin_finalizing=lambda: None,
    )

    assert observed_steps == [3, 4]
    assert result["resumed_from_step"] == 2
    assert result["checkpoint"]["latest_step"] == 4
    assert (output / "adapter_config.json").is_file()
    assert (output / "adapter_model.safetensors").is_file()
    assert (output / "tokenizer.json").is_file()


def test_adaptive_learning_rate_state_is_checkpointed_and_restored_on_resume(tmp_path, monkeypatch):
    _install_training_stubs(monkeypatch)
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text":"hello"}\n', encoding="utf-8")
    output = tmp_path / "adapter"
    config = {
        "model_path": str(model_dir),
        "dataset_path": str(dataset),
        "output_dir": str(output),
        "text_field": "text",
        "max_steps": 4,
        "sequence_length": 64,
        "learning_rate": 0.0001,
        "learning_rate_policy": "loss_plateau",
        "learning_rate_factor": 0.5,
        "learning_rate_patience": 1,
        "minimum_learning_rate": 0.000025,
        "learning_rate_improvement_threshold": 0,
        "lora_rank": 4,
        "checkpoint_interval": 2,
        "output_policy": "new",
    }
    validated = fine_tuning.validate_config(config)

    def stop_after_first_checkpoint(step, _loss):
        if step == 2:
            raise fine_tuning.FineTuningCancelledError("test interruption")

    with pytest.raises(fine_tuning.FineTuningCancelledError, match="test interruption"):
        fine_tuning._run_transformers(validated, stop_after_first_checkpoint)

    from kriya.core.fine_tuning_checkpoints import latest_checkpoint, load_checkpoint_payload

    checkpoint, state = latest_checkpoint(output)
    payload = load_checkpoint_payload(checkpoint, sys.modules["torch"])["payload"]
    assert state["training"]["learning_rate_policy"] == "loss_plateau"
    assert payload["loss_plateau_state"] == {
        "schema_version": 1,
        "initial_learning_rate": 0.0001,
        "factor": 0.5,
        "patience": 1,
        "minimum_learning_rate": 0.000025,
        "improvement_threshold": 0.0,
        "current_learning_rate": 0.00005,
        "best_loss": 0.25,
        "bad_steps": 0,
        "reductions": 1,
    }

    resume_config = {**config, "output_policy": "resume"}
    resumed = fine_tuning.validate_config(resume_config)
    observed_steps = []
    result = fine_tuning._run_transformers(
        resumed,
        lambda step, _loss: observed_steps.append(step),
        begin_finalizing=lambda: None,
    )

    assert observed_steps == [3, 4]
    assert result["resumed_from_step"] == 2
    assert result["learning_rate_policy"] == "loss_plateau"
    assert result["learning_rate_final"] == 0.000025
    assert result["learning_rate_reductions"] == 2


def test_adaptive_resume_rejects_changed_policy_settings(tmp_path, monkeypatch):
    _install_training_stubs(monkeypatch)
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text":"hello"}\n', encoding="utf-8")
    output = tmp_path / "adapter"
    config = {
        "model_path": str(model_dir),
        "dataset_path": str(dataset),
        "output_dir": str(output),
        "text_field": "text",
        "max_steps": 2,
        "sequence_length": 64,
        "learning_rate": 0.0001,
        "learning_rate_policy": "loss_plateau",
        "learning_rate_factor": 0.5,
        "learning_rate_patience": 1,
        "minimum_learning_rate": 0.000025,
        "learning_rate_improvement_threshold": 0,
        "lora_rank": 4,
        "checkpoint_interval": 1,
        "output_policy": "new",
    }
    validated = fine_tuning.validate_config(config)

    def stop_after_checkpoint(step, _loss):
        if step == 1:
            raise fine_tuning.FineTuningCancelledError("test interruption")

    with pytest.raises(fine_tuning.FineTuningCancelledError):
        fine_tuning._run_transformers(validated, stop_after_checkpoint)

    with pytest.raises(ValueError, match="adaptive learning-rate settings"):
        fine_tuning.validate_config(
            {**config, "output_policy": "resume", "learning_rate_factor": 0.25}
        )


def test_adaptive_recovery_retries_oom_with_shorter_sequence_and_persists_it(tmp_path, monkeypatch):
    _install_training_stubs(monkeypatch)
    original_from_pretrained = FakeAutoModel.from_pretrained

    def model_that_ooms_once(model_path, *, local_files_only, trust_remote_code):
        model = original_from_pretrained(
            model_path,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        model.oom_once = True
        return model

    monkeypatch.setattr(FakeAutoModel, "from_pretrained", staticmethod(model_that_ooms_once))
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text":"hello"}\n', encoding="utf-8")
    config = {
        "model_path": str(model_dir),
        "dataset_path": str(dataset),
        "output_dir": str(tmp_path / "adapter"),
        "text_field": "text",
        "max_steps": 1,
        "sequence_length": 64,
        "learning_rate": 0.0001,
        "lora_rank": 4,
        "rank_pattern": {"model.q_proj": 2},
        "checkpoint_interval": 1,
        "defer_adapter_export": True,
        "adaptive_recovery": True,
        "output_policy": "new",
    }

    result = fine_tuning._run_transformers(
        fine_tuning.validate_config(config), lambda *_args: None
    )

    assert result["requested_sequence_length"] == 64
    assert result["effective_sequence_length"] == 32
    assert result["sequence_reductions"] == 1
    assert result["adaptive_recovery"] is True
    assert result["rank_pattern"] == {"model.q_proj": 2}

    resumed_config = fine_tuning.validate_config({
        **config,
        "max_steps": 2,
        "defer_adapter_export": False,
        "output_policy": "resume",
    })
    resumed = fine_tuning._run_transformers(resumed_config, lambda *_args: None)
    assert resumed["resumed_from_step"] == 1
    assert resumed["effective_sequence_length"] == 32
    assert resumed["sequence_reductions"] == 1


def test_workspace_output_guard_accepts_only_checkpoint_folder_for_resume(tmp_path):
    from kriya.core.training_preflight import resolve_workspace_output

    workspace = tmp_path.resolve()
    outputs = workspace / "outputs"
    outputs.mkdir()
    output = outputs / "adapter"
    output.mkdir()
    (output / ".kriya-checkpoints").mkdir()

    with pytest.raises(ValueError, match="new or empty"):
        resolve_workspace_output("outputs/adapter", workspace)

    assert resolve_workspace_output(
        "outputs/adapter",
        workspace,
        allow_checkpoints=True,
    ) == output


def test_workspace_output_guard_rejects_resume_folder_with_user_files(tmp_path):
    from kriya.core.training_preflight import resolve_workspace_output

    workspace = tmp_path.resolve()
    outputs = workspace / "outputs"
    outputs.mkdir()
    output = outputs / "adapter"
    output.mkdir()
    (output / ".kriya-checkpoints").mkdir()
    (output / "do-not-overwrite.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="checkpoint directory"):
        resolve_workspace_output(
            "outputs/adapter",
            workspace,
            allow_checkpoints=True,
        )
