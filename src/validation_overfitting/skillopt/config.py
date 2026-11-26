"""Validated, serializable configuration for the optional SkillOpt integration.

Importing this module never imports SkillOpt or contacts a model endpoint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import math
from pathlib import Path
from typing import Any, Mapping

from ..config import DatasetConfig, ModelConfig, TRAIN_SAMPLING_MODES


SKILLOPT_COMMIT = "1a44050fc53aa4938a7a3927b6cca550491bfe51"
REASONING_EFFORTS = (None, "minimal", "low", "medium", "high", "xhigh")
PROPOSAL_GUIDANCE_MODES = ("dataset", "none")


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
    # Separate optimizer model (SkillOpt's default design: a strong optimizer
    # editing the skill of a frozen target). Unset: the target also optimizes.
    # The optimizer endpoint is any OpenAI Chat Completions API; requests use
    # upstream SkillOpt's reasoning-model form (max_completion_tokens and
    # reasoning_effort, no temperature or seed).
    optimizer_model: str | None = None
    optimizer_api_base: str | None = None
    optimizer_api_base_env: str | None = None
    optimizer_api_key_env: str | None = None
    optimizer_reasoning_effort: str | None = None
    optimizer_context_window: int | None = None
    # "upstream" sends target requests as upstream's OpenAI-compatible backend
    # does: model, messages and max_tokens only, so the server's generation
    # defaults (e.g. Qwen3.5 thinking and sampling) apply. "project" sends
    # temperature, seed and Qwen's enable_thinking explicitly.
    target_request: str = "project"

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("max_tokens", "optimizer_max_tokens", "context_window"):
            _integer(name, getattr(self, name))
        _integer("api_retries", self.api_retries, minimum=0)
        _number("api_timeout", self.api_timeout, minimum=0.001)
        _number("solver_temperature", self.solver_temperature, minimum=0, maximum=2)
        _number("proposer_temperature", self.proposer_temperature, minimum=0, maximum=2)
        if self.max_tokens >= self.context_window:
            raise ValueError("Model completion budgets must be smaller than context_window")
        if self.optimizer_max_tokens >= self.effective_optimizer_context_window:
            raise ValueError("Model completion budgets must be smaller than context_window")
        if not isinstance(self.enable_thinking, bool):
            raise ValueError("enable_thinking must be a boolean")
        if self.target_request not in ("project", "upstream"):
            raise ValueError("target_request must be project or upstream")
        optimizer_fields = ("optimizer_api_base", "optimizer_api_base_env", "optimizer_api_key_env",
                            "optimizer_reasoning_effort", "optimizer_context_window")
        if self.optimizer_model is None:
            if any(getattr(self, name) is not None for name in optimizer_fields):
                raise ValueError("optimizer endpoint settings require optimizer_model")
        else:
            if not isinstance(self.optimizer_model, str) or not self.optimizer_model.strip():
                raise ValueError("optimizer_model must be a nonempty string")
            if not (self.optimizer_api_base or self.optimizer_api_base_env):
                raise ValueError("optimizer_model requires optimizer_api_base or optimizer_api_base_env")
            if self.optimizer_reasoning_effort not in REASONING_EFFORTS:
                raise ValueError(f"optimizer_reasoning_effort must be one of {REASONING_EFFORTS}")
            if self.optimizer_context_window is not None:
                _integer("optimizer_context_window", self.optimizer_context_window)

    @property
    def separate_optimizer(self) -> bool:
        return self.optimizer_model is not None

    @property
    def effective_optimizer_context_window(self) -> int:
        return int(self.optimizer_context_window or self.context_window)


@dataclass(frozen=True)
class SkillOptConfig:
    models: tuple[SkillOptModelConfig, ...]
    datasets: tuple[DatasetConfig, ...]
    epochs: int = 10
    seeds: tuple[int, ...] = (0, 1, 2)
    validation_fractions: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    # An integer, or "all" for the whole training split every epoch (upstream
    # SkillOpt's default, train_size: 0).
    train_examples: int | str = 200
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
    # Upstream SkillOpt force-accepts slow updates (false). True additionally
    # gates them on the validation subset, as the v3 HARP protocol did.
    slow_update_gate: bool = True
    # "dataset" adds this project's HARP/MATH proposal guidance and JSON
    # escaping example to optimizer prompts; "none" keeps upstream prompts.
    proposal_guidance: str = "dataset"
    # Also score every validated candidate on the full test split (recorded
    # for overfitting analysis; never seen by the optimizer or the gate).
    candidate_test_evaluation: bool = False
    # LiveMathematicianBench per-call wall-clock limit in seconds (upstream
    # exec_timeout: 300). Calls that exceed it are scored wrong, so a slower
    # GPU than upstream's needs a larger value to measure the same thing.
    livemath_exec_timeout: int = 300
    # Re-check before accepting (a mitigation; 0 = upstream's gate). With k,
    # a candidate whose first validation pass beats the incumbent is measured
    # k times, the incumbent (and best) skill topped up to k measurements, and
    # the gate compares the means. Extra cost: target validation calls only.
    gate_recheck_passes: int = 0
    # Also re-check candidates whose first pass is at most this many
    # validation items below the incumbent (ties included): guards against
    # rejecting a better candidate on one unlucky pass. 0 = upstream screen.
    gate_recheck_margin_items: int = 0
    # Score an accepted skill by gate_recheck_passes fresh validation passes
    # instead of the passes that selected it (removes the winner's-curse bias
    # from the incumbent's and best's scores and from the reported score).
    gate_recheck_fresh_score: bool = False
    # A candidate becomes the best (deployed) skill only if its selection and
    # fresh passes together also beat the previous best's score.
    gate_best_confirm: bool = False
    # Re-check margin as z times the estimated noise of (one candidate pass
    # - the incumbent's k-pass mean), instead of gate_recheck_margin_items.
    gate_recheck_margin_sd: float = 0.0
    output_dir: str = "results_v7"
    # Optional global overrides; otherwise retain each model's own settings.
    solver_temperature: float | None = None
    optimizer_temperature: float | None = None
    solver_max_tokens: int | None = None
    optimizer_max_tokens: int | None = None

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
        if self.train_examples != "all":
            _integer("train_examples", self.train_examples)
        for name in (
            "epochs", "batch_size", "accumulation", "minibatch_size",
            "merge_batch_size", "workers", "analyst_workers", "learning_rate",
            "min_learning_rate", "slow_update_samples",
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
        if self.proposal_guidance not in PROPOSAL_GUIDANCE_MODES:
            raise ValueError(f"proposal_guidance must be one of {PROPOSAL_GUIDANCE_MODES}")
        for name in ("use_slow_update", "use_meta_skill", "slow_update_gate", "candidate_test_evaluation",
                     "gate_recheck_fresh_score", "gate_best_confirm"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        _integer("livemath_exec_timeout", self.livemath_exec_timeout, minimum=1)
        _integer("gate_recheck_passes", self.gate_recheck_passes, minimum=0)
        _integer("gate_recheck_margin_items", self.gate_recheck_margin_items, minimum=0)
        if self.gate_recheck_margin_items and not self.gate_recheck_passes:
            raise ValueError("gate_recheck_margin_items requires gate_recheck_passes")
        if self.gate_recheck_fresh_score and not self.gate_recheck_passes:
            raise ValueError("gate_recheck_fresh_score requires gate_recheck_passes")
        if self.gate_best_confirm and not self.gate_recheck_fresh_score:
            raise ValueError("gate_best_confirm requires gate_recheck_fresh_score")
        _number("gate_recheck_margin_sd", self.gate_recheck_margin_sd, minimum=0)
        if self.gate_recheck_margin_sd and not self.gate_recheck_passes:
            raise ValueError("gate_recheck_margin_sd requires gate_recheck_passes")
        if self.gate_recheck_margin_sd and self.gate_recheck_margin_items:
            raise ValueError("set gate_recheck_margin_items or gate_recheck_margin_sd, not both")
        if self.gate_recheck_passes and self.slow_update_gate:
            raise ValueError("gate_recheck_passes requires slow_update_gate: false")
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
        return asdict(self)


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


def samples_per_epoch(config: SkillOptConfig, train_pool_size: int) -> int:
    """Training examples per epoch: the configured count, or the whole split for "all"."""
    if config.train_examples == "all":
        return train_pool_size
    return min(int(config.train_examples), train_pool_size)
