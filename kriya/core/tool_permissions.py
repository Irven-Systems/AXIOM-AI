"""Default-deny MCP tool permissions for local KRIYA workspaces."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from kriya.core.storage import atomic_write_text, file_lock
from kriya.core.workspace_context import workspace_metadata_dir

TOOL_DESCRIPTIONS = {
    "kriya_info": "Read KRIYA release information.",
    "kriya_workspace_context": (
        "Read bounded local project, hardware, and developer-tool context; "
        "suggestions are not executed."
    ),
    "kriya_workspace_assets": (
        "List workspace-relative model and JSONL paths without reading contents."
    ),
    "kriya_workflow_save": (
        "Validate and save a non-executable workflow design of up to 64 nodes and 128 connections after explicit user approval; writes to the workspace workflow store."
    ),
    "kriya_workflow_read": (
        "Read bounded summaries or a validated non-executable workflow design from the workspace store without changing files; separate permission from workflow saving."
    ),
    "kriya_training_preflight": (
        "Check local LoRA inputs and estimates without loading weights or starting a job."
    ),
    "kriya_training_eval_overlap_preflight": (
        "Read bounded local training and evaluation JSONL to detect case- and whitespace-normalized exact overlap; returns counts and row numbers without text or hashes."
    ),
    "kriya_training_job_start": (
        "Start a local LoRA training job from workspace assets; consumes compute and writes an adapter under outputs/."
    ),
    "kriya_training_job_status": (
        "Read local LoRA job progress, wait up to 30 seconds for an outcome, and inspect safe summaries with up to 64 evenly spaced training-loss samples."
    ),
    "kriya_training_job_cancel": (
        "Request cooperative cancellation before adapter finalization for a local LoRA job."
    ),
    "kriya_autonomous_experiment_start": (
        "Start a bounded local autonomous training experiment from workspace model and JSONL paths; consumes local compute and writes experiment state and a selected adapter."
    ),
    "kriya_autonomous_experiment_status": (
        "Read one workspace-scoped autonomous experiment's bounded progress, candidate metrics, and safe workspace-relative artifact summary."
    ),
    "kriya_autonomous_experiment_cancel": (
        "Request a workspace-scoped pause for one local autonomous experiment without exposing records from other workspaces."
    ),
    "kriya_autonomous_experiment_resume": (
        "Resume one persisted workspace-scoped autonomous experiment; consumes local compute and writes its original experiment artifacts."
    ),
    "kriya_engine_preflight": (
        "Check local native model/adapter compatibility and advisory memory estimates without loading model weights or running inference."
    ),
    "kriya_engine_generate": (
        "Run one user-requested bounded prompt through KRIYA's native local engine; returns generated text and uses local compute synchronously."
    ),
    "kriya_prediction_job_start": (
        "Run a user-requested bounded local prediction job over a JSONL dataset and write source rows plus generated predictions to a new artifact under data/."
    ),
    "kriya_prediction_job_preflight": (
        "Predict bounded local JSONL prompt truncation with tokenizer-only checks; no model weights are loaded and no row values are returned."
    ),
    "kriya_prediction_job_status": (
        "List, inspect, or wait up to 30 seconds for persisted local prediction jobs; returns safe counts and paths without prompts, predictions, or logs."
    ),
    "kriya_prediction_job_cancel": (
        "Request cooperative cancellation of a local prediction job before artifact finalization begins."
    ),
    "kriya_prediction_job_resume": (
        "Resume one interrupted local prediction job only after the saved dataset, model/adapter and durable checkpoint fingerprints verify; consumes local compute and continues writing the original artifact."
    ),
    "kriya_prediction_job_examples": (
        "Inspect the first up to three identity- and hash-verified raw exact mismatches; text is off by default and bounded excerpts require explicit per-call opt-in."
    ),
    "kriya_prediction_job_compare": (
        "Compare two completed prediction jobs on hash-verified artifacts; returns exact-match transitions, offline-compatible lexical metric scores and deltas, bounded row-number samples, and workspace-relative model settings without dataset or output paths."
    ),
    "kriya_prediction_job_compare_examples": (
        "Inspect up to three hash-verified paired examples from one prediction-job transition; text is off by default and prompt excerpts require separate per-call opt-in."
    ),
    "kriya_model_list": "List locally registered models.",
    "kriya_model_info": "Inspect a local model path.",
    "kriya_dataset_inspect": (
        "Profile bounded workspace JSONL with values withheld. "
        "Sensitive-name heuristics run by default; value PII scans are opt-in."
    ),
    "kriya_dataset_clean_preview": "Preview bounded dataset cleaning counts without writing files.",
    "kriya_dataset_clean": "Write a new cleaned dataset copy inside the workspace.",
    "kriya_dataset_split_manifest": (
        "Create and return a deterministic local dataset split manifest with leakage checks; "
        "does not write dataset rows or model outputs."
    ),
    "kriya_dataset_tokenize": (
        "Tokenize a bounded local JSONL dataset with an explicitly selected local tokenizer "
        "and write a new token artifact and manifest inside the workspace."
    ),
    "kriya_adapter_allocation_plan": (
        "Estimate a LoRA adapter rank from an explicit adapter-state budget without loading a model."
    ),
    "kriya_paired_score_compare": (
        "Compare aligned precomputed score pairs with a deterministic bootstrap and return aggregate statistics only."
    ),
    "kriya_optimizer_rank_trials": (
        "Rank caller-supplied measured configuration results under explicit constraints; does not start jobs."
    ),
    "kriya_evaluation_run": "Score local precomputed outputs, including completed prediction-job artifacts, and persist aggregate metrics plus bounded run provenance without row values.",
    "kriya_evaluation_preflight": (
        "Preview bounded aggregate metrics and data-quality counts for precomputed JSONL without saving a report or returning row values."
    ),
    "kriya_evaluation_examples": (
        "Inspect raw exact mismatches from one intact saved offline evaluation; row numbers are default and bounded text requires explicit per-call opt-in."
    ),
    "kriya_evaluation_history": "Read saved aggregate evaluation metrics, compare complete reports, and inspect bounded run provenance without dataset values or local fingerprints.",
    "kriya_evaluation_compare_examples": (
        "Inspect up to three verified exact-match or per-row token-F1 examples between saved complete evaluations; row numbers and first-in-file-order exact-match examples are default, with optional deterministic hash-priority sampling and explicit per-call text opt-in."
    ),
    "kriya_system_info": "Read local hardware information.",
    "kriya_training_plan": "Create a hardware-aware training estimate.",
    "kriya_supercompress_status": "Read optional SuperCompress configuration status.",
    "kriya_supercompress": "Send context to the configured compression service.",
}
TOOL_SCOPES: dict[str, tuple[str, ...]] = {
    name: (("network",) if name == "kriya_supercompress" else ())
    + (("execution",) if name in {"kriya_training_job_start", "kriya_engine_generate", "kriya_prediction_job_start", "kriya_prediction_job_resume", "kriya_autonomous_experiment_start", "kriya_autonomous_experiment_resume"} else ())
    + (("write",) if name in {"kriya_workflow_save", "kriya_training_job_start", "kriya_prediction_job_start", "kriya_prediction_job_resume", "kriya_dataset_clean", "kriya_dataset_tokenize", "kriya_evaluation_run", "kriya_autonomous_experiment_start", "kriya_autonomous_experiment_resume", "kriya_autonomous_experiment_cancel"} else ())
    + (("read",) if name not in {"kriya_workflow_save", "kriya_training_job_cancel", "kriya_prediction_job_cancel", "kriya_autonomous_experiment_cancel"} else ())
    for name in TOOL_DESCRIPTIONS
}
_PROFILE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,48}$")


def _default_config() -> dict[str, Any]:
    return {
        "active_profile": "default",
        "profiles": {"default": {"name": "default", "allowed_tools": []}},
    }


class ToolPermissionStore:
    """Persist named tool allowlists; an absent entry never grants access."""

    def __init__(self, root: Path | None = None) -> None:
        if root is None:
            self.root = workspace_metadata_dir()
            self.workspace_root = self.root.parent
        else:
            self.root = Path(root)
            self.workspace_root = self.root.parent if self.root.name == ".kriya" else self.root
        self.policy_file = self.root / "tool_permissions.json"
        self.lock_file = self.root / ".tool_permissions.lock"

    def _read(self) -> dict[str, Any]:
        if self.root.is_symlink() or self.policy_file.is_symlink() or self.lock_file.is_symlink():
            raise ValueError(f"Invalid tool permission path: {self.policy_file}")
        if not self.policy_file.exists():
            return _default_config()
        if not self.policy_file.is_file() or self.policy_file.stat().st_size > 256_000:
            raise ValueError(f"Invalid tool permission file: {self.policy_file}")
        try:
            config = json.loads(self.policy_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid tool permission file: {self.policy_file}") from exc
        if (
            not isinstance(config, dict)
            or set(config) != {"active_profile", "profiles"}
            or not isinstance(config.get("profiles"), dict)
            or not 1 <= len(config["profiles"]) <= 25
        ):
            raise ValueError(f"Invalid tool permission file: {self.policy_file}")
        active = config.get("active_profile")
        if not isinstance(active, str) or active not in config["profiles"]:
            raise ValueError(f"Invalid active MCP profile in {self.policy_file}")
        for name, profile in config["profiles"].items():
            if (
                not isinstance(name, str)
                or not _PROFILE_NAME.fullmatch(name)
                or not isinstance(profile, dict)
                or set(profile) != {"name", "allowed_tools"}
                or profile.get("name") != name
                or not isinstance(profile.get("allowed_tools"), list)
                or len(profile["allowed_tools"]) > len(TOOL_DESCRIPTIONS)
                or any(
                    not isinstance(tool, str) or tool not in TOOL_DESCRIPTIONS
                    for tool in profile["allowed_tools"]
                )
                or len(set(profile["allowed_tools"])) != len(profile["allowed_tools"])
            ):
                raise ValueError(f"Invalid MCP profile in {self.policy_file}")
        return config

    def list(self) -> dict[str, Any]:
        config = self._read()
        return {
            "active_profile": config["active_profile"],
            "profiles": [config["profiles"][name] for name in sorted(config["profiles"])],
            "tools": [
                {"name": name, "description": description, "scopes": list(TOOL_SCOPES[name])}
                for name, description in TOOL_DESCRIPTIONS.items()
            ],
        }

    def allows(self, tool_name: str) -> bool:
        if tool_name not in TOOL_DESCRIPTIONS:
            return False
        config = self._read()
        active = config["profiles"][config["active_profile"]]
        return tool_name in active["allowed_tools"]

    def require(
        self,
        tool_name: str,
        *,
        arguments: dict[str, Any] | None = None,
    ) -> None:
        """Audit an authorization decision before execution; argument values never leave this call."""
        argument_names = list(arguments.keys()) if isinstance(arguments, dict) else []
        safe_tool_name = tool_name if isinstance(tool_name, str) else "unknown_tool"
        try:
            config = self._read()
            profile_name = config["active_profile"]
            known_tool = safe_tool_name in TOOL_DESCRIPTIONS
            allowed = known_tool and safe_tool_name in config["profiles"][profile_name]["allowed_tools"]
            reason = (
                "explicit_grant" if allowed
                else "unknown_tool" if not known_tool
                else "not_granted"
            )
        except (OSError, ValueError, TypeError, KeyError):
            profile_name = "unavailable"
            allowed = False
            reason = "invalid_policy"

        # The journal receives parameter names only. Values in the mapping are
        # intentionally never iterated, serialized, hashed, or copied.
        try:
            from kriya.core.security_events import SecurityEventStore
            SecurityEventStore(self.workspace_root).record_tool_decision(
                safe_tool_name,
                profile_name,
                allowed,
                argument_names,
                reason,
            )
        except Exception:
            raise PermissionError(
                "MCP tool permission decision could not be audited safely; access is blocked."
            ) from None

        if not allowed:
            raise PermissionError(
                f"MCP tool '{safe_tool_name}' is denied by the active KRIYA profile. "
                "Grant it in the Control Center or with the KRIYA CLI."
            )

    def save_profile(self, name: str, allowed_tools: list[str]) -> dict[str, Any]:
        self._validate_profile(name, allowed_tools)

        if self.root.is_symlink() or self.policy_file.is_symlink() or self.lock_file.is_symlink():
            raise ValueError(f"Invalid tool permission path: {self.policy_file}")
        self.root.mkdir(parents=True, exist_ok=True)
        with file_lock(self.lock_file):
            config = self._read()
            if name not in config["profiles"] and len(config["profiles"]) >= 25:
                raise ValueError("A workspace can contain at most 25 MCP profiles.")
            profile = {"name": name, "allowed_tools": sorted(allowed_tools)}
            config["profiles"][name] = profile
            self._write(config)
        return profile

    def create_profile(self, name: str) -> dict[str, Any]:
        self._validate_profile(name, [])
        if self.root.is_symlink() or self.policy_file.is_symlink() or self.lock_file.is_symlink():
            raise ValueError(f"Invalid tool permission path: {self.policy_file}")
        self.root.mkdir(parents=True, exist_ok=True)
        with file_lock(self.lock_file):
            config = self._read()
            if name in config["profiles"]:
                raise ValueError(f"MCP profile already exists: {name}")
            if len(config["profiles"]) >= 25:
                raise ValueError("A workspace can contain at most 25 MCP profiles.")
            profile = {"name": name, "allowed_tools": []}
            config["profiles"][name] = profile
            self._write(config)
        return profile

    def set_active(self, name: str) -> None:
        if self.root.is_symlink() or self.policy_file.is_symlink() or self.lock_file.is_symlink():
            raise ValueError(f"Invalid tool permission path: {self.policy_file}")
        self.root.mkdir(parents=True, exist_ok=True)
        with file_lock(self.lock_file):
            config = self._read()
            if name not in config["profiles"]:
                raise ValueError(f"Unknown MCP profile: {name}")
            config["active_profile"] = name
            self._write(config)

    def _write(self, config: dict[str, Any]) -> None:
        serialized = json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False)
        atomic_write_text(self.policy_file, serialized + "\n")

    @staticmethod
    def _validate_profile(name: str, allowed_tools: list[str]) -> None:
        if not isinstance(name, str) or not _PROFILE_NAME.fullmatch(name):
            raise ValueError("Profile names must be 1 to 48 letters, digits, underscores, or hyphens.")
        if not isinstance(allowed_tools, list) or len(allowed_tools) > len(TOOL_DESCRIPTIONS):
            raise ValueError("Profile tool list is invalid.")
        if any(not isinstance(tool, str) or tool not in TOOL_DESCRIPTIONS for tool in allowed_tools):
            raise ValueError("Profile contains an unknown MCP tool.")
        if len(set(allowed_tools)) != len(allowed_tools):
            raise ValueError("Profile tool list contains duplicates.")
