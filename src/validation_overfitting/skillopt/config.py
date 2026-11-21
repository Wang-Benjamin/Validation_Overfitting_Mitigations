"""Validated, serializable configuration for the optional SkillOpt integration.

Importing this module never imports SkillOpt or contacts a model endpoint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import math
from pathlib import Path
from typing import Any, Mapping

from ..config import DatasetConfig, ModelConfig, TRAIN_SAMPLING_MODES
from .holdouts import HOLDOUT_STRATEGIES


SKILLOPT_COMMIT = "1a44050fc53aa4938a7a3927b6cca550491bfe51"


def _integer(name: str, value: Any, *, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        bound = "positive" if minimum == 1 else "nonnegative"
        raise ValueError(f"{name} must be a {bound} integer")


def _number(name: str, value: Any, *, minimum: float, maximum: float | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be between {minimum} and {maximum}")


@dataclass(frozen=True)
class SkillOptModelConfig(ModelConfig):
    """Existing endpoint settings plus SkillOpt context and generation budgets.

    ``max_tokens`` is the solver completion limit; ``proposer_temperature`` is
    the optimizer temperature, retaining the existing endpoint configuration
    vocabulary. Global solver/optimizer overrides are applied by the parent
    configuration. Tokenizer IDs name the real checkpoint, not its served alias.
    """

    context_window: int = 32768
    tokenizer_model: str | None = None
    tokenizer_revision: str | None = None
    optimizer_max_tokens: int = 4096
    api_timeout: float = 300.0
    enable_thinking: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("max_tokens", "optimizer_max_tokens", "context_window"):
            _integer(name, getattr(self, name))
        _integer("api_retries", self.api_retries, minimum=0)
        _number("api_timeout", self.api_timeout, minimum=0.001)
        _number("solver_temperature", self.solver_temperature, minimum=0, maximum=2)
        _number("proposer_temperature", self.proposer_temperature, minimum=0, maximum=2)
        if self.max_tokens >= self.context_window or self.optimizer_max_tokens >= self.context_window:
            raise ValueError("Model completion budgets must be smaller than context_window")
        if not isinstance(self.enable_thinking, bool):
            raise ValueError("enable_thinking must be a boolean")


@dataclass(frozen=True)
class SkillOptConfig:
    models: tuple[SkillOptModelConfig, ...]
    datasets: tuple[DatasetConfig, ...]
    epochs: int = 10
    seeds: tuple[int, ...] = (0, 1, 2)
    validation_fractions: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    train_examples: int = 200
    train_sampling: str = "per_epoch"
    batch_size: int = 40
    accumulation: int = 1
    minibatch_size: int = 8
    merge_batch_size: int = 8
    workers: int = 16
    analyst_workers: int = 16
    learning_rate: int = 4
    min_learning_rate: int = 2
    lr_scheduler: str = "cosine"
    slow_update_samples: int = 20
    use_slow_update: bool = True
    use_meta_skill: bool = True
    output_dir: str = "results_v7"
    # Optional global overrides; otherwise retain each model's own settings.
    solver_temperature: float | None = None
    optimizer_temperature: float | None = None
    solver_max_tokens: int | None = None
    optimizer_max_tokens: int | None = None
    validation_holdouts: int = 1
    validation_holdout_strategy: str = "majority"
    guard_fast_edits: bool = False
    grounded_slow_updates: bool = False

    def __post_init__(self) -> None:
        converted_models = tuple(
            item if isinstance(item, SkillOptModelConfig)
            else SkillOptModelConfig(**item.public_dict()) if isinstance(item, ModelConfig)
            else SkillOptModelConfig(**item)
            for item in self.models
        )
        converted_datasets = tuple(
            item if isinstance(item, DatasetConfig) else DatasetConfig(**item)
            for item in self.datasets
        )
        object.__setattr__(self, "datasets", converted_datasets)
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(self, "validation_fractions", tuple(self.validation_fractions))
        if not converted_models or not converted_datasets:
            raise ValueError("At least one model and dataset are required")
        if len({model.name for model in converted_models}) != len(converted_models):
            raise ValueError("Model names must be unique")
        if len({dataset.name for dataset in converted_datasets}) != len(converted_datasets):
            raise ValueError("Dataset names must be unique")
        for name in (
            "epochs", "train_examples", "batch_size", "accumulation", "minibatch_size",
            "merge_batch_size", "workers", "analyst_workers", "learning_rate",
            "min_learning_rate", "slow_update_samples", "validation_holdouts",
        ):
            _integer(name, getattr(self, name))
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate cannot exceed learning_rate")
        if self.merge_batch_size < 2:
            raise ValueError("merge_batch_size must be at least 2")
        if self.lr_scheduler not in ("cosine", "constant"):
            raise ValueError("lr_scheduler must be cosine or constant")
        if self.train_sampling not in TRAIN_SAMPLING_MODES:
            raise ValueError(f"train_sampling must be one of {TRAIN_SAMPLING_MODES}")
        if self.validation_holdout_strategy not in HOLDOUT_STRATEGIES:
            raise ValueError(f"validation_holdout_strategy must be one of {HOLDOUT_STRATEGIES}")
        if self.validation_holdout_strategy != "majority" and self.validation_holdouts < 2:
            raise ValueError("majority_pooled requires at least two validation_holdouts")
        for name in ("use_slow_update", "use_meta_skill", "guard_fast_edits", "grounded_slow_updates"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if self.grounded_slow_updates and not self.use_slow_update:
            raise ValueError("grounded_slow_updates requires use_slow_update")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be nonempty and unique")
        for seed in self.seeds:
            _integer("seed", seed, minimum=0)
        if not self.validation_fractions or len(set(self.validation_fractions)) != len(self.validation_fractions):
            raise ValueError("validation_fractions must be nonempty and unique")
        for fraction in self.validation_fractions:
            _number("validation_fraction", fraction, minimum=0, maximum=1)
            if fraction == 0:
                raise ValueError("validation_fractions must be in (0, 1]")
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be a nonempty path string")
        for name in ("solver_max_tokens", "optimizer_max_tokens"):
            if getattr(self, name) is not None:
                _integer(name, getattr(self, name))
        for name in ("solver_temperature", "optimizer_temperature"):
            if getattr(self, name) is not None:
                _number(name, getattr(self, name), minimum=0, maximum=2)
        model_overrides = {
            target: value for target, value in (
                ("max_tokens", self.solver_max_tokens),
                ("optimizer_max_tokens", self.optimizer_max_tokens),
                ("solver_temperature", self.solver_temperature),
                ("proposer_temperature", self.optimizer_temperature),
            ) if value is not None
        }
        object.__setattr__(self, "models", tuple(replace(model, **model_overrides) for model in converted_models))

    def public_dict(self) -> dict[str, Any]:
        """Return reproducibility settings, containing credential names only."""
        settings = asdict(self)
        if self.validation_holdouts == 1:
            settings.pop("validation_holdouts")
        if self.validation_holdout_strategy == "majority":
            settings.pop("validation_holdout_strategy")
        for name in ("guard_fast_edits", "grounded_slow_updates"):
            if not getattr(self, name):
                settings.pop(name)
        return settings


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> SkillOptConfig:
    """Load YAML, apply non-None CLI overrides, then validate every field."""
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("SkillOpt configuration must be a YAML mapping")
    if overrides:
        raw.update({key: value for key, value in overrides.items() if value is not None})
    allowed = {field.name for field in fields(SkillOptConfig)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown SkillOpt configuration fields: {', '.join(sorted(unknown))}")
    for name in ("models", "datasets", "seeds", "validation_fractions"):
        if name in raw and not isinstance(raw[name], (tuple, list)):
            raise ValueError(f"{name} must be a YAML list")
    try:
        return SkillOptConfig(**raw)
    except TypeError as exc:
        raise ValueError(f"Invalid SkillOpt configuration: {exc}") from exc
