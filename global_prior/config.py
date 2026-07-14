"""Typed configuration and deterministic YAML composition.

Configuration files are merged from left to right.  Command-line overrides use
``section.key=value`` notation and are validated against the dataclasses; an
unknown key is an error instead of a silently ignored experiment setting.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence, TypeVar, get_args, get_origin, get_type_hints

import yaml


@dataclass
class ModelConfig:
    # 0 means infer the exact ordered feature schema from the first sample.
    input_dim: int = 0
    hidden_dim: int = 128
    local_blocks: int = 2
    refinement_blocks: int = 2
    global_blocks: int = 4
    attention_heads: int = 8
    mlp_expansion: int = 4
    dropout: float = 0.1
    max_global_tokens: int = 512
    coarse_level_offset: int = 3
    max_delta: float = 0.5
    auxiliary_normal: bool = False
    global_reasoning: bool = True


@dataclass
class LossConfig:
    lambda_grid: float = 1.0
    lambda_normal: float = 0.1
    lambda_delta: float = 0.01
    lambda_gate: float = 0.1
    lambda_unc: float = 0.05
    lambda_inv: float = 0.1
    surface_tau: float = 0.1
    gate_tau: float = 0.5
    charbonnier_epsilon: float = 1.0e-3


@dataclass
class OptimizerConfig:
    name: str = "AdamW"
    learning_rate: float = 2.0e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 500
    scheduler: str = "cosine"
    gradient_clip: float = 1.0


@dataclass
class TrainingConfig:
    train_dirs: list[str] = field(default_factory=lambda: ["data/voxel_pairs/train"])
    val_dirs: list[str] = field(default_factory=lambda: ["data/voxel_pairs/val"])
    output_dir: str = "checkpoints/global_prior/mvp"
    epochs: int = 100
    max_steps: int | None = None
    batch_size: int = 1
    gradient_accumulation: int = 1
    num_workers: int = 0
    precision: str = "bf16"
    seed: int = 0
    validate_every: int = 1
    save_every: int = 1
    log_every: int = 20
    deterministic: bool = True
    device: str = "auto"
    overfit: bool = False
    resume: str | None = None


@dataclass
class MaskingConfig:
    enabled: bool = True
    validation_enabled: bool = True
    families: list[str] = field(
        default_factory=lambda: [
            "random_surface",
            "spatial_block",
            "octree_branch",
            "low_visibility",
            "high_photo_residual",
            "coarse_voxel",
        ]
    )
    probability: float = 1.0
    min_fraction: float = 0.1
    max_fraction: float = 0.5
    mask_geometry: bool = True
    mask_appearance: bool = True
    mask_evidence: bool = True


@dataclass
class StateCorruptionConfig:
    enabled: bool = True
    probability: float = 0.5
    # Numeric values below describe severity level 1.  Dataset construction
    # scales them monotonically for levels 2 and 3.
    severity: int = 1
    density_noise_std: float = 0.15
    normal_noise_degrees: float = 10.0
    neighbor_drop_probability: float = 0.1
    appearance_drop_probability: float = 0.1
    evidence_noise_std: float = 0.05
    coarsen_branches: bool = True
    incomplete_subdivision: bool = True


@dataclass
class GlobalPriorConfig:
    enabled: bool = False
    checkpoint: str | None = None
    mode: str = "correction"
    start_iter: int = 5000
    end_iter: int = 16000
    interval: int = 1000
    step_size: float = 0.1
    max_grid_delta: float = 0.5
    momentum_keep: float = 0.0
    coarse_level_offset: int = 3
    max_global_tokens: int = 512
    use_photo_stats: bool = True
    use_depth_stats: bool = True
    use_multiview_stats: bool = True
    num_cameras: int = 0
    export_iterations: list[int] = field(
        default_factory=lambda: [5000, 8000, 12000, 16000, 20000]
    )
    regularization_weight: float = 0.05
    ambiguity_coefficients: list[float] = field(
        default_factory=lambda: [1.0, 1.0, 1.0, 0.5, 1.0]
    )

    def validate(self) -> None:
        if self.mode not in {"correction", "regularization", "disabled"}:
            raise ValueError(f"Unsupported global-prior mode: {self.mode!r}")
        if self.interval <= 0:
            raise ValueError("global_prior.interval must be positive")
        if self.start_iter > self.end_iter:
            raise ValueError("global_prior.start_iter must not exceed end_iter")
        if not 0.0 <= self.momentum_keep <= 1.0:
            raise ValueError("global_prior.momentum_keep must lie in [0, 1]")
        if not 0.0 < self.step_size <= 1.0:
            raise ValueError("global_prior.step_size must lie in (0, 1]")
        if self.max_global_tokens <= 0:
            raise ValueError("global_prior.max_global_tokens must be positive")
        if self.num_cameras < 0:
            raise ValueError("global_prior.num_cameras cannot be negative")
        if len(self.ambiguity_coefficients) != 5 or any(
            value < 0 for value in self.ambiguity_coefficients
        ):
            raise ValueError(
                "global_prior.ambiguity_coefficients must contain five non-negative values"
            )


@dataclass
class ExportConfig:
    iterations: list[int] = field(
        default_factory=lambda: [5000, 8000, 12000, 16000, 20000]
    )
    output_dir: str = "data/voxel_states"
    format_version: int = 1
    coarse_level_offset: int = 3
    include_optimizer_state: bool = False
    deterministic_statistics_pass: bool = True


@dataclass
class ExperimentConfig:
    name: str = "global_sparse_voxel_prior"
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    state_corruption: StateCorruptionConfig = field(default_factory=StateCorruptionConfig)
    global_prior: GlobalPriorConfig = field(default_factory=GlobalPriorConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        self.global_prior.validate()
        if self.model.input_dim < 0:
            raise ValueError("model.input_dim must be zero (infer) or positive")
        if self.model.hidden_dim % self.model.attention_heads:
            raise ValueError("model.hidden_dim must be divisible by attention_heads")
        if self.masking.min_fraction > self.masking.max_fraction:
            raise ValueError("masking.min_fraction must not exceed max_fraction")
        if not 0.0 <= self.masking.probability <= 1.0:
            raise ValueError("masking.probability must lie in [0, 1]")
        if not 0.0 <= self.state_corruption.probability <= 1.0:
            raise ValueError("state_corruption.probability must lie in [0, 1]")
        if self.state_corruption.severity not in {1, 2, 3}:
            raise ValueError("state_corruption.severity must be 1, 2, or 3")
        if self.training.gradient_accumulation <= 0:
            raise ValueError("training.gradient_accumulation must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


T = TypeVar("T")


def _deep_merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), Mapping):
            base[key] = _deep_merge(dict(base[key]), value)
        else:
            base[key] = value
    return base


def _parse_override_value(raw: str) -> Any:
    # YAML handles booleans, null, numbers, lists, and quoted strings while
    # preserving ordinary paths as strings.
    return yaml.safe_load(raw)


def apply_overrides(config: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    result = dict(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}")
        path, raw_value = item.split("=", 1)
        keys = path.split(".")
        cursor: dict[str, Any] = result
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], Mapping):
                raise KeyError(f"Unknown configuration path: {path}")
            cursor = cursor[key]
        if keys[-1] not in cursor:
            raise KeyError(f"Unknown configuration key: {path}")
        cursor[keys[-1]] = _parse_override_value(raw_value)
    return result


def _coerce_dataclass(cls: type[T], values: Mapping[str, Any], path: str = "") -> T:
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        prefix = f"{path}." if path else ""
        raise KeyError(f"Unknown configuration keys: {', '.join(prefix + k for k in unknown)}")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in values.items():
        annotation = hints.get(name, known[name].type)
        if dataclasses.is_dataclass(annotation) and isinstance(value, Mapping):
            child_path = f"{path}.{name}" if path else name
            kwargs[name] = _coerce_dataclass(annotation, value, child_path)
        elif get_origin(annotation) is tuple and isinstance(value, list):
            kwargs[name] = tuple(value)
        else:
            # Resolve Optional[dataclass] should one be added later.
            dataclass_arg = next(
                (arg for arg in get_args(annotation) if dataclasses.is_dataclass(arg)), None
            )
            if dataclass_arg is not None and isinstance(value, Mapping):
                kwargs[name] = _coerce_dataclass(dataclass_arg, value, name)
            else:
                kwargs[name] = value
    return cls(**kwargs)


def load_config(
    paths: str | Path | Sequence[str | Path] | None = None,
    overrides: Sequence[str] = (),
) -> ExperimentConfig:
    """Load and validate one or more experiment YAML files."""

    merged = ExperimentConfig().to_dict()
    if paths is None:
        path_list: list[str | Path] = []
    elif isinstance(paths, (str, Path)):
        path_list = [paths]
    else:
        path_list = list(paths)
    for path_like in path_list:
        path = Path(path_like)
        with path.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle) or {}
        if not isinstance(document, Mapping):
            raise TypeError(f"Configuration root in {path} must be a mapping")
        merged = _deep_merge(merged, document)
    merged = apply_overrides(merged, overrides)
    config = _coerce_dataclass(ExperimentConfig, merged)
    config.validate()
    return config


def dump_config(config: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)


def config_fingerprint(config: ExperimentConfig) -> str:
    """Return canonical JSON suitable for hashing in a run manifest."""

    return json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":"))
