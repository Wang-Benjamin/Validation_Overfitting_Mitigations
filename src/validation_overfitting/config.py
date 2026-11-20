"""Configuration parsing and validation for reproducible experiment runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any


DATASET_NAMES = ("harp", "math", "livemath")
TRAIN_SAMPLING_MODES = ("fixed", "per_epoch")
SUMMARY_MODES = ("map_reduce", "rolling", "error_tagging")
# error_grounded_v1: map-reduce error ledger plus sampled failed examples
# (results_v3). v3: per-error tagging and targeted section edits (results_v5
# with per-fraction baselines; earlier runs remain in results_v4).
PROPOSER_PROTOCOLS = ("error_grounded_v1", "v3")


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model: str
    api_base: str | None = None
    api_base_env: str | None = None
    api_key_env: str | None = None
    solver_temperature: float = 0.0
    proposer_temperature: float = 0.7
    max_tokens: int = 4096
    api_retries: int = 3

    def __post_init__(self) -> None:
        if not self.name or not self.model:
            raise ValueError("Model name and ID cannot be empty")
        if self.max_tokens < 1 or self.api_retries < 0:
            raise ValueError("max_tokens must be positive and api_retries nonnegative")
        if not 0 <= self.solver_temperature <= 2 or not 0 <= self.proposer_temperature <= 2:
            raise ValueError("Model temperatures must be in [0, 2]")

    def resolved_api_base(self) -> str:
        # Prefer an explicitly-set environment variable when it contains a
        # nonempty value. Otherwise fall back to the configured `api_base`.
        if self.api_base_env:
            env_value = os.getenv(self.api_base_env)
            if env_value and env_value.strip():
                return env_value
        if self.api_base and str(self.api_base).strip():
            return self.api_base
        raise ValueError(f"Model {self.name!r} has no API base URL")

    def resolved_api_key(self) -> str | None:
        # Return None when no API key environment variable is configured so
        # downstream callers can allow the LM client to apply its own
        # environment-based fallbacks. An explicit empty string was being
        # forwarded to the router and caused an "empty credential" error.
        if not self.api_key_env:
            return None
        value = os.getenv(self.api_key_env)
        if not value:
            raise ValueError(f"Model {self.name!r} requires {self.api_key_env} to be set")
        return value

    def public_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    # Pinned source (None for the built-in pin) and split settings.
    source_url: str | None = None
    sha256: str | None = None
    split: str | None = None
    stratify_by: tuple[str, ...] | None = None
    split_seed: int | None = None

    def __post_init__(self) -> None:
        if self.name not in DATASET_NAMES:
            raise ValueError(f"Unknown dataset name: {self.name}")
        if self.split_seed is None:
            object.__setattr__(self, "split_seed", 42 if self.name == "livemath" else 0)
        if self.stratify_by is not None and not isinstance(self.stratify_by, tuple):
            object.__setattr__(self, "stratify_by", tuple(self.stratify_by))
        if isinstance(self.split_seed, bool) or not isinstance(self.split_seed, int):
            raise ValueError("split_seed must be an integer")
        if (self.source_url is None) != (self.sha256 is None):
            raise ValueError(f"{self.name.upper()} needs both source_url and sha256, or neither for the built-in pin")
        if self.name == "livemath":
            if self.split not in (None, "skillopt_manifest"):
                raise ValueError("LIVEMATH supports only split: skillopt_manifest")
            if self.stratify_by not in (None, ("theorem_type",)):
                raise ValueError("LIVEMATH supports only stratify_by: [theorem_type]")
            if self.split_seed != 42:
                raise ValueError("LIVEMATH uses SkillOpt's fixed split_seed: 42")
        elif self.split not in (None, "stratified_70_15_15"):
            raise ValueError(f"{self.name.upper()} supports only split: stratified_70_15_15")
        if self.name != "livemath" and self.stratify_by not in (None, ("level", "subject")):
            raise ValueError(f"{self.name.upper()} supports only stratify_by: [level, subject]")

    def loader_options(self) -> dict[str, Any]:
        """Keyword options for ``load_dataset_bundle`` besides name and seed."""

        options: dict[str, Any] = {"split_seed": self.split_seed}
        if self.source_url is not None:
            options.update(source_url=self.source_url, sha256=self.sha256)
        return options


@dataclass(frozen=True)
class ProposerConfig:
    # A candidate shorter than this is rejected and regenerated like a duplicate.
    min_candidate_chars: int = 200

    def __post_init__(self) -> None:
        if isinstance(self.min_candidate_chars, bool) or not isinstance(self.min_candidate_chars, int) \
                or self.min_candidate_chars < 0:
            raise ValueError("proposer.min_candidate_chars must be a nonnegative integer")


@dataclass(frozen=True)
class AcceptanceConfig:
    # greedy (strictly better) or threshold (better by at least min_gain);
    # fresh_validation and thresholdout are documented TODOs.
    rule: str = "greedy"
    min_gain: float = 0.0

    def __post_init__(self) -> None:
        self.to_rule()  # validates

    def to_rule(self) -> Any:
        from .optimization.acceptance import AcceptanceRule

        return AcceptanceRule(self.rule, self.min_gain)


@dataclass(frozen=True)
class ExperimentConfig:
    models: tuple[ModelConfig, ...]
    datasets: tuple[DatasetConfig, ...]
    epochs: int = 10
    seeds: tuple[int, ...] = (0, 1, 2)
    validation_fractions: tuple[float, ...] = (0.25, 0.5, 1.0)
    candidate_count: int = 4
    output_dir: str = "runs"
    max_feedback_chars: int = 24_000
    # None uses the whole training split every epoch (the original protocol).
    train_examples: int | None = None
    train_sampling: str = "fixed"
    # map_reduce summarizes feedback chunks concurrently and merges them;
    # rolling folds them into one memory in order (the original protocol);
    # error_tagging tags every wrong training answer (proposer_protocol v3 only).
    summary_mode: str = "map_reduce"
    proposer_protocol: str = "error_grounded_v1"
    # The fixed error-type list of proposer_protocol v3 (relative to the working directory).
    error_types: str = "configs/error_types.yaml"
    proposer: ProposerConfig = ProposerConfig()
    acceptance: AcceptanceConfig = AcceptanceConfig()
    # Every candidate is also scored on this many test questions (fixed by
    # split_seed, stratified by level) for analysis only; 0 disables, "all"
    # uses the whole test split.
    candidate_test_examples: int | str = 300

    def __post_init__(self) -> None:
        if isinstance(self.proposer, dict):
            object.__setattr__(self, "proposer", ProposerConfig(**self.proposer))
        if isinstance(self.acceptance, dict):
            object.__setattr__(self, "acceptance", AcceptanceConfig(**self.acceptance))
        if not self.models:
            raise ValueError("At least one model is required")
        if not self.datasets:
            raise ValueError("At least one dataset is required")
        if len({m.name for m in self.models}) != len(self.models):
            raise ValueError("Model names must be unique")
        if len({d.name for d in self.datasets}) != len(self.datasets):
            raise ValueError("Dataset names must be unique")
        if any(d.name not in DATASET_NAMES for d in self.datasets):
            raise ValueError(f"Dataset names must be one of {DATASET_NAMES}")
        if self.epochs < 1 or self.candidate_count < 1:
            raise ValueError("epochs and candidate_count must be positive")
        if not self.seeds or not self.validation_fractions:
            raise ValueError("seeds and validation_fractions cannot be empty")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        if len(set(self.validation_fractions)) != len(self.validation_fractions):
            raise ValueError("validation_fractions must be unique")
        if any(not 0 < x <= 1 for x in self.validation_fractions):
            raise ValueError("validation_fractions must be in (0, 1]")
        if 1.0 not in self.validation_fractions:
            raise ValueError("validation_fractions must include 1.0")
        if self.train_examples is not None and (
            isinstance(self.train_examples, bool)
            or not isinstance(self.train_examples, int)
            or self.train_examples < 1
        ):
            raise ValueError("train_examples must be a positive integer or null")
        if self.train_sampling not in TRAIN_SAMPLING_MODES:
            raise ValueError(f"train_sampling must be one of {TRAIN_SAMPLING_MODES}")
        if self.candidate_test_examples != "all" and (
            isinstance(self.candidate_test_examples, bool)
            or not isinstance(self.candidate_test_examples, int)
            or self.candidate_test_examples < 0
        ):
            raise ValueError("candidate_test_examples must be a nonnegative integer or 'all'")
        if self.summary_mode not in SUMMARY_MODES:
            raise ValueError(f"summary_mode must be one of {SUMMARY_MODES}")
        if self.proposer_protocol not in PROPOSER_PROTOCOLS:
            raise ValueError(f"proposer_protocol must be one of {PROPOSER_PROTOCOLS}")
        if (self.proposer_protocol == "v3") != (self.summary_mode == "error_tagging"):
            raise ValueError("proposer_protocol v3 requires summary_mode error_tagging, and only v3 supports it")
        if not 0 < self.max_feedback_chars:
            raise ValueError("max_feedback_chars must be positive")

    def public_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a YAML mapping")
    models_raw = raw.get("models", [])
    datasets_raw = raw.get("datasets", [])
    if not isinstance(models_raw, list) or not isinstance(datasets_raw, list):
        raise ValueError("models and datasets must be YAML lists")
    models = tuple(ModelConfig(**item) for item in models_raw)
    datasets = tuple(DatasetConfig(**item) for item in datasets_raw)
    fields = {k: v for k, v in raw.items() if k not in {"models", "datasets"}}
    if "seeds" in fields:
        fields["seeds"] = tuple(fields["seeds"])
    if "validation_fractions" in fields:
        fields["validation_fractions"] = tuple(fields["validation_fractions"])
    return ExperimentConfig(models=models, datasets=datasets, **fields)
