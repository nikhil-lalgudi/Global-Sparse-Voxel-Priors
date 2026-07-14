"""Train-set and robust per-feature normalization for voxel scenes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch import Tensor

from .scene_format import VoxelScene


NORMALIZATION_FORMAT = "global_sparse_voxel_prior.normalization"
NORMALIZATION_VERSION = 1


@dataclass(frozen=True)
class SceneNormalizationStats:
    """Statistics fitted only on the training split and stored in checkpoints."""

    density_mean: Tensor
    density_std: Tensor
    evidence_lower: Tensor
    evidence_upper: Tensor
    evidence_names: tuple[str, ...]
    visibility_columns: tuple[int, ...]
    visibility_scale: Tensor
    level_min: int
    level_max: int
    log_size_mean: Tensor
    log_size_std: Tensor
    lower_quantile: float = 0.05
    upper_quantile: float = 0.95

    def __post_init__(self) -> None:
        scalar_names = ("density_mean", "density_std", "log_size_mean", "log_size_std")
        for name in scalar_names:
            tensor = getattr(self, name)
            if not isinstance(tensor, Tensor) or tensor.numel() != 1 or not tensor.is_floating_point():
                raise ValueError(f"{name} must be a floating scalar tensor")
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} must be finite")
        width = len(self.evidence_names)
        if self.evidence_lower.shape != (width,) or self.evidence_upper.shape != (width,):
            raise ValueError("evidence bounds must match evidence_names")
        if self.visibility_scale.shape != (width,):
            raise ValueError("visibility_scale must match evidence_names")
        if bool((self.evidence_upper <= self.evidence_lower).any()):
            raise ValueError("every evidence upper bound must exceed its lower bound")
        if float(self.density_std) <= 0 or float(self.log_size_std) <= 0:
            raise ValueError("standard deviations must be positive")
        if self.level_min < 0 or self.level_max < self.level_min:
            raise ValueError("invalid octree level range")
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("quantiles must satisfy 0 <= lower < upper <= 1")
        if any(index < 0 or index >= width for index in self.visibility_columns):
            raise IndexError("visibility column is out of range")

    def state_dict(self, *, cpu: bool = True) -> dict[str, Any]:
        def stored(value: Tensor) -> Tensor:
            return value.detach().cpu() if cpu else value.detach()

        return {
            "format": NORMALIZATION_FORMAT,
            "version": NORMALIZATION_VERSION,
            "density_mean": stored(self.density_mean),
            "density_std": stored(self.density_std),
            "evidence_lower": stored(self.evidence_lower),
            "evidence_upper": stored(self.evidence_upper),
            "evidence_names": list(self.evidence_names),
            "visibility_columns": list(self.visibility_columns),
            "visibility_scale": stored(self.visibility_scale),
            "level_min": self.level_min,
            "level_max": self.level_max,
            "log_size_mean": stored(self.log_size_mean),
            "log_size_std": stored(self.log_size_std),
            "lower_quantile": self.lower_quantile,
            "upper_quantile": self.upper_quantile,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "SceneNormalizationStats":
        if state.get("format", NORMALIZATION_FORMAT) != NORMALIZATION_FORMAT:
            raise ValueError("unsupported normalization statistics format")
        if int(state.get("version", NORMALIZATION_VERSION)) != NORMALIZATION_VERSION:
            raise ValueError("unsupported normalization statistics version")
        keys = (
            "density_mean",
            "density_std",
            "evidence_lower",
            "evidence_upper",
            "evidence_names",
            "visibility_columns",
            "visibility_scale",
            "level_min",
            "level_max",
            "log_size_mean",
            "log_size_std",
        )
        missing = [key for key in keys if key not in state]
        if missing:
            raise KeyError(f"normalization state is missing {missing}")
        return cls(
            density_mean=state["density_mean"],
            density_std=state["density_std"],
            evidence_lower=state["evidence_lower"],
            evidence_upper=state["evidence_upper"],
            evidence_names=tuple(state["evidence_names"]),
            visibility_columns=tuple(int(value) for value in state["visibility_columns"]),
            visibility_scale=state["visibility_scale"],
            level_min=int(state["level_min"]),
            level_max=int(state["level_max"]),
            log_size_mean=state["log_size_mean"],
            log_size_std=state["log_size_std"],
            lower_quantile=float(state.get("lower_quantile", 0.05)),
            upper_quantile=float(state.get("upper_quantile", 0.95)),
        )

    def to(self, device: torch.device | str) -> "SceneNormalizationStats":
        return replace(
            self,
            density_mean=self.density_mean.to(device),
            density_std=self.density_std.to(device),
            evidence_lower=self.evidence_lower.to(device),
            evidence_upper=self.evidence_upper.to(device),
            visibility_scale=self.visibility_scale.to(device),
            log_size_mean=self.log_size_mean.to(device),
            log_size_std=self.log_size_std.to(device),
        )

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(cpu=True), destination)
        return destination

    @classmethod
    def load(cls, path: str | Path, *, map_location: str | torch.device = "cpu") -> "SceneNormalizationStats":
        try:
            state = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:
            state = torch.load(path, map_location=map_location)
        return cls.from_state_dict(state)


def _feature_names(scene: VoxelScene) -> tuple[str, ...]:
    if scene.evidence_names:
        return scene.evidence_names
    return tuple(f"feature_{index}" for index in range(scene.token_evidence.shape[1]))


def _is_visibility_name(name: str) -> bool:
    normalized = name.lower()
    return normalized in {
        "visibility",
        "visibility_count",
        "num_cameras",
        "camera_count",
        "observing_camera_count",
    }


def _is_residual_name(name: str) -> bool:
    normalized = name.lower()
    return any(token in normalized for token in ("residual", "error", "disagreement"))


def _evidence_validity(scene: VoxelScene, name: str) -> Tensor | None:
    for mask_name in (f"has_evidence_{name}", f"evidence_valid_{name}"):
        mask = scene.mask_column(mask_name)
        if mask is not None:
            return mask.bool()
    return None


def fit_normalization_stats(
    scenes: Iterable[VoxelScene],
    *,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    eps: float = 1e-6,
) -> SceneNormalizationStats:
    """Fit train-set density stats and robust evidence percentiles."""

    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("quantiles must satisfy 0 <= lower < upper <= 1")
    if eps <= 0:
        raise ValueError("eps must be positive")
    scene_list = list(scenes)
    if not scene_list:
        raise ValueError("at least one scene is required to fit normalization")
    for scene in scene_list:
        scene.validate()
    names = _feature_names(scene_list[0])
    for scene in scene_list[1:]:
        if _feature_names(scene) != names:
            raise ValueError("all scenes must use the same evidence names and ordering")
    density = torch.cat([scene.geo_grid_logits.detach().float().cpu().reshape(-1) for scene in scene_list])
    density_mean = density.mean() if density.numel() else torch.tensor(0.0)
    density_std = density.std(unbiased=False).clamp_min(eps) if density.numel() else torch.tensor(1.0)
    width = len(names)
    if width:
        evidence = torch.cat([scene.token_evidence.detach().float().cpu() for scene in scene_list], dim=0)
        finite = torch.isfinite(evidence)
        cursor = 0
        for scene in scene_list:
            end = cursor + scene.num_voxels
            for column, name in enumerate(names):
                validity = _evidence_validity(scene, name)
                if validity is not None:
                    finite[cursor:end, column] &= validity.detach().cpu()
            cursor = end
        lower_values: list[Tensor] = []
        upper_values: list[Tensor] = []
        visibility_scale_values: list[Tensor] = []
        for column, name in enumerate(names):
            values = evidence[:, column][finite[:, column]]
            if values.numel():
                low = torch.quantile(values, lower_quantile)
                high = torch.quantile(values, upper_quantile)
                if float(high - low) < eps:
                    high = low + eps
                scale = values.max().clamp_min(1)
            else:
                low, high, scale = torch.tensor(0.0), torch.tensor(1.0), torch.tensor(1.0)
            lower_values.append(low)
            upper_values.append(high)
            if _is_visibility_name(name):
                camera_counts = [
                    float(scene.metadata.get("num_cameras", 0)) for scene in scene_list
                ]
                scale = torch.tensor(max(camera_counts + [float(scale), 1.0]))
            visibility_scale_values.append(scale)
        evidence_lower = torch.stack(lower_values)
        evidence_upper = torch.stack(upper_values)
        visibility_scale = torch.stack(visibility_scale_values)
    else:
        evidence_lower = torch.empty(0)
        evidence_upper = torch.empty(0)
        visibility_scale = torch.empty(0)
    visibility_columns = tuple(index for index, name in enumerate(names) if _is_visibility_name(name))
    all_levels = torch.cat([scene.levels.detach().cpu().long() for scene in scene_list])
    level_min = int(all_levels.min()) if all_levels.numel() else 0
    level_max = int(all_levels.max()) if all_levels.numel() else level_min
    log_sizes = torch.cat(
        [
            torch.log((scene.vox_size.detach().float().cpu() / scene.scene_extent.detach().float().cpu()).clamp_min(eps)).reshape(-1)
            for scene in scene_list
        ]
    )
    log_size_mean = log_sizes.mean() if log_sizes.numel() else torch.tensor(0.0)
    log_size_std = log_sizes.std(unbiased=False).clamp_min(eps) if log_sizes.numel() else torch.tensor(1.0)
    return SceneNormalizationStats(
        density_mean=density_mean.reshape(()),
        density_std=density_std.reshape(()),
        evidence_lower=evidence_lower,
        evidence_upper=evidence_upper,
        evidence_names=names,
        visibility_columns=visibility_columns,
        visibility_scale=visibility_scale,
        level_min=level_min,
        level_max=level_max,
        log_size_mean=log_size_mean.reshape(()),
        log_size_std=log_size_std.reshape(()),
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
    )


def normalize_density_logits(values: Tensor, stats: SceneNormalizationStats) -> Tensor:
    """Apply train-set density standardization without changing shape."""

    return (values - stats.density_mean.to(values)) / stats.density_std.to(values)


def denormalize_density_logits(values: Tensor, stats: SceneNormalizationStats) -> Tensor:
    return values * stats.density_std.to(values) + stats.density_mean.to(values)


def normalize_evidence(
    evidence: Tensor,
    stats: SceneNormalizationStats,
    *,
    num_cameras: int | None = None,
    clip: bool = True,
    robust_per_scene: bool = False,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Robust-percentile normalize residuals and camera-normalize visibility."""

    if evidence.ndim != 2 or evidence.shape[1] != len(stats.evidence_names):
        raise ValueError("evidence width does not match normalization statistics")
    if valid_mask is not None and valid_mask.shape != evidence.shape:
        raise ValueError("valid_mask must match the evidence shape")
    result = evidence.clone()
    lower = stats.evidence_lower.to(evidence)
    upper = stats.evidence_upper.to(evidence)
    result = (result - lower) / (upper - lower).clamp_min(1e-8)
    if clip:
        result = result.clamp(0, 1)
    for column in stats.visibility_columns:
        scale = float(num_cameras) if num_cameras is not None and num_cameras > 0 else stats.visibility_scale[column]
        result[:, column] = evidence[:, column] / torch.as_tensor(scale, device=evidence.device, dtype=evidence.dtype).clamp_min(1)
        if clip:
            result[:, column].clamp_(0, 1)
    if robust_per_scene:
        for column, name in enumerate(stats.evidence_names):
            if not _is_residual_name(name) or evidence.shape[0] == 0:
                continue
            selected = (
                torch.ones(evidence.shape[0], dtype=torch.bool, device=evidence.device)
                if valid_mask is None
                else valid_mask[:, column].to(device=evidence.device, dtype=torch.bool)
            )
            values = evidence[:, column][selected]
            if values.numel() == 0:
                continue
            low = torch.quantile(values, stats.lower_quantile)
            high = torch.quantile(values, stats.upper_quantile)
            result[:, column] = (evidence[:, column] - low) / (high - low).clamp_min(1e-8)
            if clip:
                result[:, column].clamp_(0, 1)
    return result


def normalize_scene(
    scene: VoxelScene,
    stats: SceneNormalizationStats,
    *,
    clip_evidence: bool = True,
) -> VoxelScene:
    """Return a consistently normalized scene while preserving octree identity."""

    if scene.metadata.get("normalization_version") is not None:
        raise ValueError("scene is already normalized")
    if _feature_names(scene) != stats.evidence_names:
        raise ValueError("scene evidence schema does not match normalization statistics")
    extent = scene.scene_extent.to(scene.vox_center)
    center = scene.scene_center.to(scene.vox_center)
    metadata = dict(scene.metadata)
    metadata.update(
        {
            "normalization_version": NORMALIZATION_VERSION,
            "raw_scene_center": scene.scene_center.detach().cpu(),
            "raw_scene_extent": scene.scene_extent.detach().cpu(),
            "density_normalization_mean": float(stats.density_mean),
            "density_normalization_std": float(stats.density_std),
            "level_min": stats.level_min,
            "level_max": stats.level_max,
            "log_size_mean": float(stats.log_size_mean),
            "log_size_std": float(stats.log_size_std),
        }
    )
    normalized_target = (
        None
        if scene.target_geo_grid_logits is None
        else normalize_density_logits(scene.target_geo_grid_logits, stats)
    )
    evidence_validity = torch.ones_like(scene.token_evidence, dtype=torch.bool)
    for column, name in enumerate(stats.evidence_names):
        validity = _evidence_validity(scene, name)
        if validity is not None:
            evidence_validity[:, column] = validity.to(evidence_validity.device)
    normalized_evidence = normalize_evidence(
        scene.token_evidence,
        stats,
        num_cameras=int(scene.metadata.get("num_cameras", 0)) or None,
        clip=clip_evidence,
        robust_per_scene=True,
        valid_mask=evidence_validity,
    )
    for column, name in enumerate(stats.evidence_names):
        validity = _evidence_validity(scene, name)
        if validity is not None:
            normalized_evidence[:, column] = torch.where(
                validity.to(normalized_evidence.device),
                normalized_evidence[:, column],
                torch.zeros_like(normalized_evidence[:, column]),
            )
    return scene.replace(
        scene_center=torch.zeros_like(scene.scene_center),
        scene_extent=torch.ones_like(scene.scene_extent),
        vox_center=(scene.vox_center - center) / extent,
        vox_size=scene.vox_size / extent,
        geo_grid_logits=normalize_density_logits(scene.geo_grid_logits, stats),
        token_evidence=normalized_evidence,
        target_geo_grid_logits=normalized_target,
        metadata=metadata,
    )


class SceneNormalizer:
    """Small callable wrapper convenient for datasets and checkpoints."""

    def __init__(self, stats: SceneNormalizationStats, *, clip_evidence: bool = True) -> None:
        self.stats = stats
        self.clip_evidence = bool(clip_evidence)

    def __call__(self, scene: VoxelScene) -> VoxelScene:
        return normalize_scene(scene, self.stats, clip_evidence=self.clip_evidence)

    def state_dict(self) -> dict[str, Any]:
        return self.stats.state_dict(cpu=True)
