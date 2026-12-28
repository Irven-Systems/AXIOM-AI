"""Architecture-aware memory estimates and hardware-keyed calibration.

All estimates in this module are planning signals. A measured worker peak is
kept separate from an analytic estimate, and a calibrated interval is only a
descriptive range over persisted observations with the exact same memory
configuration and hardware fingerprint. The module has no optional runtime
dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any


_ESTIMATOR_VERSION = 1
_GIB = 1024**3
_DEFAULT_RUNTIME_RESERVE_BYTES = 256 * 1024**2
_UNCALIBRATED_LOW_FACTOR = 0.75
_UNCALIBRATED_HIGH_FACTOR = 1.5

_NON_MEMORY_TRAINING_FIELDS = frozenset(
    {
        "model_path",
        "dataset_path",
        "output_dir",
        "output_directory",
        "text_field",
        "learning_rate",
        "learning_rate_policy",
        "learning_rate_factor",
        "learning_rate_patience",
        "minimum_learning_rate",
        "learning_rate_improvement_threshold",
        "max_steps",
        "checkpoint_interval",
        "defer_adapter_export",
        "output_policy",
        "seed",
        "random_seed",
        "time_budget_seconds",
        "experiment_id",
    }
)


@dataclass(frozen=True)
class PredictionInterval:
    """A byte range with its provenance and sample count."""

    lower_bytes: int
    upper_bytes: int
    method: str
    sample_count: int


@dataclass(frozen=True)
class MemoryReport:
    """An explicit estimate/measured comparison for one memory configuration."""

    architecture: str | None
    hardware_fingerprint: str
    config_fingerprint: str
    estimated_peak_bytes: int | None
    measured_peak_median_bytes: int | None
    prediction_interval: PredictionInterval | None
    conservative_upper_bound_bytes: int | None
    calibration_status: str
    calibration_sample_count: int
    out_of_distribution: bool
    out_of_distribution_reasons: tuple[str, ...]
    parameter_count: int | None
    parameter_count_method: str
    components_bytes: Mapping[str, int]
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly report without changing estimate semantics."""
        result = asdict(self)
        return result


@dataclass(frozen=True)
class MemoryObservation:
    """A persisted worker memory measurement with calibration keys."""

    hardware_fingerprint: str
    config_fingerprint: str
    architecture_fingerprint: str
    measured_peak_bytes: int
    measurement_source: str
    device: str | None
    features: Mapping[str, int]
    estimated_peak_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        result = asdict(value)
        if isinstance(result, dict):
            return result
    raise TypeError(f"{label} must be a mapping or dataclass instance.")


def _json_value(value: Any) -> Any:
    """Convert stable configuration data to JSON primitives or reject it."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Memory configuration values must be finite.")
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _json_value(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if is_dataclass(value):
        return _json_value(asdict(value))
    raise TypeError(f"Unsupported memory configuration value: {type(value).__name__}.")


def _digest(value: Any) -> str:
    encoded = json.dumps(
        _json_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stable_hardware_fields(
    hardware: Mapping[str, Any] | Any | None,
    training_config: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]:
    details = _mapping(hardware, "hardware")
    training = _mapping(training_config, "training_config")
    fields = (
        "os_name",
        "architecture",
        "cpu_cores",
        "ram_gb",
        "gpu_name",
        "vram_gb",
        "cuda_available",
        "backend",
        "device",
    )
    stable = {field: details[field] for field in fields if field in details}
    backend = training.get("backend", training.get("device"))
    if backend is not None:
        stable["backend"] = backend
    return stable or {"hardware": "unknown"}


def hardware_fingerprint(
    hardware: Mapping[str, Any] | Any | None,
    training_config: Mapping[str, Any] | Any | None = None,
) -> str:
    """Hash stable host/device properties, excluding volatile free-memory data."""
    return _digest({"schema": _ESTIMATOR_VERSION, "hardware": _stable_hardware_fields(hardware, training_config)})


def _memory_training_fields(training: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in training.items()
        if key not in _NON_MEMORY_TRAINING_FIELDS
    }


def memory_config_fingerprint(
    model_config: Mapping[str, Any] | Any,
    training_config: Mapping[str, Any] | Any | None = None,
    hardware: Mapping[str, Any] | Any | None = None,
) -> str:
    """Return the invalidation key for an architecture, training shape and device."""
    model = _mapping(model_config, "model_config")
    training = _mapping(training_config, "training_config")
    return _digest(
        {
            "estimator_version": _ESTIMATOR_VERSION,
            "model_config": model,
            "training_config": _memory_training_fields(training),
            "hardware": _stable_hardware_fields(hardware, training),
        }
    )


def _first_positive_int(config: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = config.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
    return None


def _architecture_name(model: Mapping[str, Any]) -> str | None:
    architectures = model.get("architectures")
    if isinstance(architectures, (list, tuple)) and architectures:
        if isinstance(architectures[0], str) and architectures[0].strip():
            return architectures[0].strip()
    if isinstance(architectures, str) and architectures.strip():
        return architectures.strip()
    for key in ("model_type", "architecture"):
        value = model.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _model_parameter_count(model: Mapping[str, Any]) -> tuple[int | None, str, dict[str, int]]:
    direct_count = _first_positive_int(model, "parameter_count", "num_parameters", "n_params")
    if direct_count is not None:
        return direct_count, "model configuration parameter count", {}

    hidden = _first_positive_int(model, "hidden_size", "n_embd", "d_model", "n_hidden")
    layers = _first_positive_int(model, "num_hidden_layers", "n_layer", "num_layers", "decoder_layers")
    heads = _first_positive_int(model, "num_attention_heads", "n_head", "num_heads", "n_heads")
    vocab = _first_positive_int(model, "vocab_size", "n_vocab")
    if hidden is None or layers is None or heads is None or vocab is None:
        return None, "unavailable: incomplete architecture dimensions", {}

    configured_head_dim = _first_positive_int(model, "head_dim", "attention_head_dim")
    if configured_head_dim is None:
        if hidden % heads:
            return None, "unavailable: hidden size is not divisible by attention heads", {}
        head_dim = hidden // heads
    else:
        head_dim = configured_head_dim
    kv_heads = _first_positive_int(model, "num_key_value_heads", "num_kv_heads", "multi_query_group_num") or heads
    kv_dim = head_dim * kv_heads

    intermediate = _first_positive_int(
        model, "intermediate_size", "n_inner", "ffn_dim", "d_ff", "moe_intermediate_size",
    )
    assumptions: dict[str, int] = {}
    if intermediate is None:
        intermediate = hidden * 4
        assumptions["assumed_intermediate_size"] = intermediate

    model_type = str(model.get("model_type") or "").casefold()
    experts = _first_positive_int(model, "num_local_experts", "num_experts") or 1
    embedding_parameters = vocab * hidden
    if not bool(model.get("tie_word_embeddings", False)):
        embedding_parameters += vocab * hidden
    if model_type in {"gpt2", "gpt_neo", "gpt_neox", "opt"}:
        position_count = _first_positive_int(model, "max_position_embeddings", "n_positions", "n_ctx")
        if position_count is not None:
            embedding_parameters += position_count * hidden

    attention_parameters = 2 * hidden * hidden + 2 * hidden * kv_dim
    attention_bias = model.get("attention_bias") is True or model.get("add_qkv_bias") is True
    if attention_bias:
        attention_parameters += 2 * hidden + 2 * kv_dim

    mlp_parameters = 3 * hidden * intermediate * experts
    if model.get("mlp_bias") is True or (model.get("bias") is True and model_type in {"gpt2", "gpt_neo", "gpt_neox"}):
        mlp_parameters += (2 * intermediate + hidden) * experts

    norm_parameters = 2 * hidden
    if model_type == "qwen3" or model.get("qk_norm") is True or model.get("qk_layernorm") is True:
        norm_parameters += 2 * head_dim

    per_layer = attention_parameters + mlp_parameters + norm_parameters
    # Decoder-only checkpoints normally have one final output normalization
    # after the repeated blocks. It is separate from each block's two norms.
    count = embedding_parameters + layers * per_layer + hidden
    assumptions.update(
        {
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "intermediate_size": intermediate,
            "num_experts": experts,
            "vocab_size": vocab,
        }
    )
    return count, "analytic transformer architecture estimate", assumptions


def _dtype_bytes(model: Mapping[str, Any], training: Mapping[str, Any]) -> tuple[int, str]:
    dtype = training.get("dtype", training.get("precision", model.get("torch_dtype", model.get("dtype"))))
    if dtype is None:
        return 4, "dtype missing; assumed float32 base weights"
    normalized = str(dtype).casefold().replace("torch.", "")
    sizes = {
        "float64": 8,
        "fp64": 8,
        "double": 8,
        "float32": 4,
        "fp32": 4,
        "float": 4,
        "float16": 2,
        "fp16": 2,
        "half": 2,
        "bfloat16": 2,
        "bf16": 2,
        "int8": 1,
        "uint8": 1,
        "fp8": 1,
    }
    size = sizes.get(normalized)
    if size is None:
        return 4, f"unrecognized dtype {dtype!r}; assumed float32"
    return size, f"base weight dtype {normalized} ({size} bytes per parameter)"


def _features(model: Mapping[str, Any], training: Mapping[str, Any]) -> dict[str, int]:
    hidden = _first_positive_int(model, "hidden_size", "n_embd", "d_model", "n_hidden") or 0
    layers = _first_positive_int(model, "num_hidden_layers", "n_layer", "num_layers", "decoder_layers") or 0
    heads = _first_positive_int(model, "num_attention_heads", "n_head", "num_heads", "n_heads") or 0
    vocab = _first_positive_int(model, "vocab_size", "n_vocab") or 0
    seq = _first_positive_int(training, "sequence_length", "max_seq_length", "context_length") or 512
    batch = _first_positive_int(training, "batch_size", "per_device_train_batch_size") or 1
    rank = _first_positive_int(training, "lora_rank", "adapter_rank", "rank") or 8
    return {
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "vocab_size": vocab,
        "sequence_length": seq,
        "batch_size": batch,
        "lora_rank": rank,
    }


def _architecture_fingerprint(model: Mapping[str, Any]) -> str:
    architecture = _architecture_name(model)
    keys = (
        "model_type",
        "hidden_size",
        "n_embd",
        "d_model",
        "num_hidden_layers",
        "n_layer",
        "num_layers",
        "num_attention_heads",
        "n_head",
        "num_heads",
        "num_key_value_heads",
        "num_kv_heads",
        "head_dim",
        "intermediate_size",
        "n_inner",
        "ffn_dim",
        "vocab_size",
        "tie_word_embeddings",
        "num_local_experts",
        "num_experts",
    )
    signature = {"architecture": architecture}
    for key in keys:
        if key in model:
            signature[key] = model[key]
    return _digest({"schema": _ESTIMATOR_VERSION, "architecture": signature})


def _feature_value(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _parse_observation(value: MemoryObservation | Mapping[str, Any]) -> MemoryObservation | None:
    if isinstance(value, MemoryObservation):
        return value
    if not isinstance(value, Mapping):
        return None
    hardware_key = value.get("hardware_fingerprint")
    config_key = value.get("config_fingerprint")
    architecture_key = value.get("architecture_fingerprint")
    measured = _feature_value(value.get("measured_peak_bytes"))
    source = value.get("measurement_source")
    if (
        not isinstance(hardware_key, str)
        or not isinstance(config_key, str)
        or not isinstance(architecture_key, str)
        or measured is None
        or measured <= 0
        or not isinstance(source, str)
    ):
        return None
    raw_features = value.get("features")
    features: dict[str, int] = {}
    if isinstance(raw_features, Mapping):
        for key, raw in raw_features.items():
            parsed = _feature_value(raw)
            if isinstance(key, str) and parsed is not None:
                features[key] = parsed
    estimated = _feature_value(value.get("estimated_peak_bytes"))
    if estimated == 0:
        estimated = None
    device = value.get("device")
    return MemoryObservation(
        hardware_fingerprint=hardware_key,
        config_fingerprint=config_key,
        architecture_fingerprint=architecture_key,
        measured_peak_bytes=measured,
        measurement_source=source,
        device=device if isinstance(device, str) else None,
        features=features,
        estimated_peak_bytes=estimated,
    )


def _measurement_peak(memory_measurement: Mapping[str, Any]) -> tuple[int, str]:
    device = str(memory_measurement.get("device") or "").casefold()
    if device.startswith("cuda"):
        candidates = (
            ("peak_allocated_bytes", "torch CUDA allocator peak allocated bytes"),
            ("peak_reserved_bytes", "torch CUDA allocator peak reserved bytes"),
        )
    else:
        candidates = (
            ("peak_allocated_bytes", "worker-reported peak allocated bytes"),
            ("process_peak_rss_bytes", "process peak RSS bytes"),
            ("peak_reserved_bytes", "worker-reported peak reserved bytes"),
        )
    for field, source in candidates:
        value = memory_measurement.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            reported_source = memory_measurement.get("source")
            if isinstance(reported_source, str) and reported_source.strip():
                source = f"{source}; {reported_source.strip()}"
            return value, source
    raise ValueError("Worker observation has no positive peak memory measurement.")


def make_memory_observation(
    *,
    model_config: Mapping[str, Any] | Any,
    training_config: Mapping[str, Any] | Any | None,
    hardware: Mapping[str, Any] | Any | None,
    memory_measurement: Mapping[str, Any],
    estimated_peak_bytes: int | None = None,
) -> dict[str, Any]:
    """Build a JSON-friendly calibration row from persisted worker telemetry.

    CUDA uses allocator peak allocated bytes. CPU uses process peak RSS when
    available. End-of-run counters are deliberately not treated as peaks.
    """
    if not isinstance(memory_measurement, Mapping):
        raise TypeError("memory_measurement must be a mapping.")
    model = _mapping(model_config, "model_config")
    training = _mapping(training_config, "training_config")
    measured, source = _measurement_peak(memory_measurement)
    if estimated_peak_bytes is not None and (
        isinstance(estimated_peak_bytes, bool)
        or not isinstance(estimated_peak_bytes, int)
        or estimated_peak_bytes <= 0
    ):
        raise ValueError("estimated_peak_bytes must be a positive integer when provided.")
    device = memory_measurement.get("device")
    return {
        "schema_version": _ESTIMATOR_VERSION,
        "kind": "measured_memory_observation",
        "hardware_fingerprint": hardware_fingerprint(hardware, training),
        "config_fingerprint": memory_config_fingerprint(model, training, hardware),
        "architecture_fingerprint": _architecture_fingerprint(model),
        "measured_peak_bytes": measured,
        "estimated_peak_bytes": estimated_peak_bytes,
        "measurement_source": source,
        "device": device if isinstance(device, str) else None,
        "features": _features(model, training),
    }


def _quantile(values: Sequence[int], quantile: float) -> int:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a quantile without values.")
    position = (len(ordered) - 1) * quantile
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return ordered[lower_index]
    fraction = position - lower_index
    return int(math.ceil(ordered[lower_index] * (1 - fraction) + ordered[upper_index] * fraction))


def _out_of_distribution_reasons(
    observations: Sequence[MemoryObservation],
    *,
    hardware_key: str,
    architecture_key: str,
    features: Mapping[str, int],
) -> tuple[str, ...]:
    if not observations:
        return ()
    same_arch = [row for row in observations if row.architecture_fingerprint == architecture_key]
    same_hardware_arch = [row for row in same_arch if row.hardware_fingerprint == hardware_key]
    reasons: list[str] = []
    if same_arch and not same_hardware_arch:
        reasons.append("hardware fingerprint has no persisted observations for this architecture")
    if not same_arch:
        reasons.append("architecture fingerprint has no persisted observations")
    if same_hardware_arch:
        for feature in ("hidden_size", "num_hidden_layers", "sequence_length", "batch_size", "lora_rank", "vocab_size"):
            requested = features.get(feature, 0)
            observed = [row.features[feature] for row in same_hardware_arch if feature in row.features]
            if observed and (requested < min(observed) or requested > max(observed)):
                reasons.append(
                    f"{feature}={requested} is outside the observed range {min(observed)}..{max(observed)}"
                )
    return tuple(reasons)


def estimate_memory(
    model_config: Mapping[str, Any] | Any,
    training_config: Mapping[str, Any] | Any | None = None,
    hardware: Mapping[str, Any] | Any | None = None,
    observations: Sequence[MemoryObservation | Mapping[str, Any]] = (),
) -> MemoryReport:
    """Estimate local LoRA training peak memory and apply exact-key calibration.

    The analytic estimate is architecture-aware for common decoder-only
    Transformers configurations. Unsupported or incomplete configurations
    produce an unavailable estimate instead of a fabricated value.
    """
    model = _mapping(model_config, "model_config")
    training = _mapping(training_config, "training_config")
    if not isinstance(observations, Sequence) or isinstance(observations, (str, bytes)):
        raise TypeError("observations must be a sequence of persisted worker rows.")
    parsed_observations = tuple(
        row for item in observations if (row := _parse_observation(item)) is not None
    )

    architecture = _architecture_name(model)
    parameter_count, parameter_method, architecture_assumptions = _model_parameter_count(model)
    hardware_key = hardware_fingerprint(hardware, training)
    config_key = memory_config_fingerprint(model, training, hardware)
    architecture_key = _architecture_fingerprint(model)
    feature_values = _features(model, training)

    assumptions: list[str] = [
        "Estimate is a planning heuristic, not a guarantee that the model will fit.",
        "Base checkpoint weights are modeled separately from LoRA trainable state and activations.",
        "No measured accuracy or coverage claim is made from the sample count.",
    ]
    assumptions.extend(f"{key}={value} derived or assumed by the architecture model" for key, value in architecture_assumptions.items())
    dtype_size, dtype_assumption = _dtype_bytes(model, training)
    assumptions.append(dtype_assumption)

    if parameter_count is None:
        return MemoryReport(
            architecture=architecture,
            hardware_fingerprint=hardware_key,
            config_fingerprint=config_key,
            estimated_peak_bytes=None,
            measured_peak_median_bytes=None,
            prediction_interval=None,
            conservative_upper_bound_bytes=None,
            calibration_status="unavailable: insufficient architecture metadata",
            calibration_sample_count=0,
            out_of_distribution=False,
            out_of_distribution_reasons=(),
            parameter_count=None,
            parameter_count_method=parameter_method,
            components_bytes={},
            assumptions=tuple(assumptions),
        )

    hidden = feature_values["hidden_size"]
    layers = feature_values["num_hidden_layers"]
    heads = feature_values["num_attention_heads"]
    sequence = feature_values["sequence_length"]
    batch = feature_values["batch_size"]
    rank = feature_values["lora_rank"]
    kv_heads = _first_positive_int(model, "num_key_value_heads", "num_kv_heads", "multi_query_group_num") or heads
    head_dim = _first_positive_int(model, "head_dim", "attention_head_dim") or (hidden // heads if heads else 0)
    intermediate = _first_positive_int(model, "intermediate_size", "n_inner", "ffn_dim", "d_ff", "moe_intermediate_size") or hidden * 4

    adapter_parameters = 0
    if hidden and layers and head_dim:
        # Approximate the common attention and MLP target linears selected by
        # the local PEFT trainer. Explicit target-module overrides are still
        # fingerprinted, but their topology is not guessed here.
        modules_per_layer = 9 * hidden + 2 * head_dim * kv_heads + 3 * intermediate
        adapter_parameters = layers * rank * modules_per_layer
    base_weights = parameter_count * dtype_size
    adapter_weights = adapter_parameters * dtype_size
    adapter_gradients = adapter_parameters * dtype_size
    optimizer_state = adapter_parameters * 8
    gradient_checkpointing = bool(
        training.get("gradient_checkpointing") or training.get("activation_checkpointing")
    )
    activation_multiplier = 2 if gradient_checkpointing else 6
    activation_bytes = batch * sequence * hidden * layers * dtype_size * activation_multiplier
    attention_workspace = batch * heads * sequence * sequence * dtype_size if heads else 0
    runtime_reserve = _DEFAULT_RUNTIME_RESERVE_BYTES
    components = {
        "base_weights": base_weights,
        "adapter_weights": adapter_weights,
        "adapter_gradients": adapter_gradients,
        "optimizer_state": optimizer_state,
        "activations": activation_bytes,
        "attention_workspace": attention_workspace,
        "runtime_reserve": runtime_reserve,
    }
    raw_total = sum(components.values())
    estimate = math.ceil(raw_total * 1.25)
    assumptions.extend(
        (
            "LoRA rank defaults to 8 when absent; batch size defaults to 1 and sequence length to 512.",
            "Adapter state assumes common attention and MLP projection targets with Adam-style two-moment optimizer state.",
            "Activation storage uses a simple layer, batch and sequence proxy; gradient checkpointing lowers its multiplier.",
            "A 25% planning margin is applied after component estimates; a 256 MiB runtime reserve is included.",
        )
    )

    exact = [
        row for row in parsed_observations
        if row.hardware_fingerprint == hardware_key and row.config_fingerprint == config_key
    ]
    ood_reasons = _out_of_distribution_reasons(
        parsed_observations,
        hardware_key=hardware_key,
        architecture_key=architecture_key,
        features=feature_values,
    )
    measured_median: int | None = None
    if exact:
        measured_values = [row.measured_peak_bytes for row in exact]
        estimated_values = [row.estimated_peak_bytes for row in exact if row.estimated_peak_bytes is not None]
        baseline_estimate = int(round(sum(estimated_values) / len(estimated_values))) if estimated_values else estimate
        residuals = [value - baseline_estimate for value in measured_values]
        measured_median = _quantile(measured_values, 0.5)
        interval = PredictionInterval(
            lower_bytes=max(0, baseline_estimate + _quantile(residuals, 0.1)),
            upper_bytes=max(baseline_estimate, baseline_estimate + _quantile(residuals, 0.9)),
            method="empirical 10th–90th percentile residual range; descriptive, not coverage-guaranteed",
            sample_count=len(exact),
        )
        conservative = max(
            math.ceil(estimate * _UNCALIBRATED_HIGH_FACTOR),
            math.ceil(max(measured_values) * 1.1),
            interval.upper_bytes,
        )
        calibration_status = "calibrated_exact_hardware_config"
        calibration_count = len(exact)
    else:
        interval = PredictionInterval(
            lower_bytes=math.floor(estimate * _UNCALIBRATED_LOW_FACTOR),
            upper_bytes=math.ceil(estimate * _UNCALIBRATED_HIGH_FACTOR),
            method="uncalibrated heuristic range; not a statistical prediction interval",
            sample_count=0,
        )
        conservative = interval.upper_bytes
        calibration_status = "unavailable: no exact hardware/config observations"
        calibration_count = 0

    if ood_reasons:
        calibration_status = "out_of_distribution: " + "; ".join(ood_reasons)
    return MemoryReport(
        architecture=architecture,
        hardware_fingerprint=hardware_key,
        config_fingerprint=config_key,
        estimated_peak_bytes=estimate,
        measured_peak_median_bytes=measured_median,
        prediction_interval=interval,
        conservative_upper_bound_bytes=conservative,
        calibration_status=calibration_status,
        calibration_sample_count=calibration_count,
        out_of_distribution=bool(ood_reasons),
        out_of_distribution_reasons=ood_reasons,
        parameter_count=parameter_count,
        parameter_count_method=parameter_method,
        components_bytes=components,
        assumptions=tuple(assumptions),
    )


__all__ = [
    "MemoryObservation",
    "MemoryReport",
    "PredictionInterval",
    "estimate_memory",
    "hardware_fingerprint",
    "make_memory_observation",
    "memory_config_fingerprint",
]
