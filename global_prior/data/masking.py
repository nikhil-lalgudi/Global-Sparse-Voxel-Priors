"""Structured masks that emulate sparse-reconstruction failure modes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F

from .features import VoxelFeatureBundle, analytic_center_normal, gather_corner_logits
from .scene_format import VoxelScene
from global_prior.graph.parent_map import truncate_octpath


class MaskFamily(str, Enum):
    RANDOM_SURFACE = "random_surface"
    SPATIAL_BLOCK = "spatial_block"
    OCTREE_BRANCH = "octree_branch"
    PLANAR_REGION = "planar_region"
    LOW_VISIBILITY = "low_visibility"
    HIGH_PHOTOMETRIC_RESIDUAL = "high_photometric_residual"
    COARSE_VOXEL = "coarse_voxel"


ALL_MASK_FAMILIES = tuple(MaskFamily)


def _mask_family(value: MaskFamily | str) -> MaskFamily:
    aliases = {
        "high_photo_residual": MaskFamily.HIGH_PHOTOMETRIC_RESIDUAL,
        "high_photometric_residual": MaskFamily.HIGH_PHOTOMETRIC_RESIDUAL,
        "random_surface_token": MaskFamily.RANDOM_SURFACE,
        "contiguous_spatial_block": MaskFamily.SPATIAL_BLOCK,
    }
    if isinstance(value, MaskFamily):
        return value
    text = str(value)
    return aliases[text] if text in aliases else MaskFamily(text)


@dataclass(frozen=True)
class MaskingConfig:
    """Distribution over mask families and feature groups."""

    min_fraction: float = 0.10
    max_fraction: float = 0.50
    families: tuple[MaskFamily, ...] = ALL_MASK_FAMILIES
    family_weights: tuple[float, ...] | None = None
    corner_probability: float = 1.0
    normal_probability: float = 0.75
    appearance_probability: float = 0.50
    depth_probability: float = 0.50
    photometric_probability: float = 0.75
    neighbor_probability: float = 0.50
    planar_normal_cosine: float = 0.90
    strict_evidence: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.min_fraction <= self.max_fraction <= 1:
            raise ValueError("mask fractions must satisfy 0 <= min <= max <= 1")
        if not self.families:
            raise ValueError("at least one mask family is required")
        canonical = tuple(_mask_family(family) for family in self.families)
        object.__setattr__(self, "families", canonical)
        if self.family_weights is not None:
            if len(self.family_weights) != len(canonical):
                raise ValueError("family_weights must match families")
            if any(weight < 0 for weight in self.family_weights) or sum(self.family_weights) <= 0:
                raise ValueError("family weights must be non-negative with a positive sum")
        for name in (
            "corner_probability",
            "normal_probability",
            "appearance_probability",
            "depth_probability",
            "photometric_probability",
            "neighbor_probability",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not -1 <= self.planar_normal_cosine <= 1:
            raise ValueError("planar_normal_cosine must lie in [-1, 1]")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MaskingConfig":
        return cls(
            min_fraction=float(value.get("min_fraction", 0.10)),
            max_fraction=float(value.get("max_fraction", 0.50)),
            families=tuple(value.get("families", ALL_MASK_FAMILIES)),
        )


@dataclass
class StructuredMask:
    """Voxel selection plus modality-specific masks and a reproducibility record."""

    family: MaskFamily
    voxel_mask: Tensor
    corner_mask: Tensor
    normal_mask: Tensor
    appearance_mask: Tensor
    depth_mask: Tensor
    photometric_mask: Tensor
    neighbor_mask: Tensor
    seed: int
    parameters: dict[str, Any]

    def __post_init__(self) -> None:
        self.family = MaskFamily(self.family)
        if self.voxel_mask.ndim != 1 or self.voxel_mask.dtype != torch.bool:
            raise ValueError("voxel_mask must be boolean with shape [N]")
        n = self.voxel_mask.shape[0]
        if self.corner_mask.shape != (n, 8) or self.corner_mask.dtype != torch.bool:
            raise ValueError("corner_mask must be boolean with shape [N, 8]")
        for name in (
            "normal_mask",
            "appearance_mask",
            "depth_mask",
            "photometric_mask",
            "neighbor_mask",
        ):
            value = getattr(self, name)
            if value.shape != (n,) or value.dtype != torch.bool:
                raise ValueError(f"{name} must be boolean with shape [N]")
            if bool((value & ~self.voxel_mask).any()):
                raise ValueError(f"{name} cannot select an unmasked voxel")
        if bool((self.corner_mask.any(dim=-1) & ~self.voxel_mask).any()):
            raise ValueError("corner_mask cannot select an unmasked voxel")

    @property
    def num_masked(self) -> int:
        return int(self.voxel_mask.sum())

    @property
    def field_masks(self) -> dict[str, Tensor]:
        return {
            "corner_density": self.corner_mask.any(dim=-1),
            "normal": self.normal_mask,
            "appearance": self.appearance_mask,
            "depth": self.depth_mask,
            "photometric": self.photometric_mask,
            "neighbor_summary": self.neighbor_mask,
        }

    def to(self, device: torch.device | str) -> "StructuredMask":
        return StructuredMask(
            family=self.family,
            voxel_mask=self.voxel_mask.to(device),
            corner_mask=self.corner_mask.to(device),
            normal_mask=self.normal_mask.to(device),
            appearance_mask=self.appearance_mask.to(device),
            depth_mask=self.depth_mask.to(device),
            photometric_mask=self.photometric_mask.to(device),
            neighbor_mask=self.neighbor_mask.to(device),
            seed=self.seed,
            parameters=dict(self.parameters),
        )


def _generator(seed: int | None, generator: torch.Generator | None) -> tuple[torch.Generator, int]:
    if generator is not None:
        resolved_seed = int(generator.initial_seed()) if seed is None else int(seed)
        return generator, resolved_seed
    resolved_seed = int(torch.seed() if seed is None else seed)
    result = torch.Generator(device="cpu")
    result.manual_seed(resolved_seed)
    return result, resolved_seed


def _uniform(generator: torch.Generator, low: float, high: float) -> float:
    if low == high:
        return low
    return low + (high - low) * float(torch.rand((), generator=generator))


def _choose_family(config: MaskingConfig, generator: torch.Generator) -> MaskFamily:
    if len(config.families) == 1:
        return config.families[0]
    weights = torch.tensor(
        config.family_weights or (1.0,) * len(config.families), dtype=torch.float32
    )
    index = int(torch.multinomial(weights, 1, generator=generator))
    return config.families[index]


def _candidate_mask(scene: VoxelScene) -> Tensor:
    surface = scene.mask_column("is_surface_candidate")
    if surface is not None and bool(surface.any()):
        return surface.detach().cpu()
    inside = scene.mask_column("is_inside_bound")
    if inside is not None and bool(inside.any()):
        return inside.detach().cpu()
    return torch.ones(scene.num_voxels, dtype=torch.bool)


def _target_count(candidate_count: int, fraction: float) -> int:
    if candidate_count <= 0 or fraction <= 0:
        return 0
    return min(candidate_count, max(1, int(round(candidate_count * fraction))))


def _select_random(candidates: Tensor, count: int, generator: torch.Generator) -> Tensor:
    indices = torch.nonzero(candidates, as_tuple=False).flatten()
    result = torch.zeros_like(candidates)
    if count and indices.numel():
        chosen = indices[torch.randperm(indices.numel(), generator=generator)[:count]]
        result[chosen] = True
    return result


def _select_block(
    scene: VoxelScene,
    candidates: Tensor,
    count: int,
    generator: torch.Generator,
) -> tuple[Tensor, dict[str, Any]]:
    indices = torch.nonzero(candidates, as_tuple=False).flatten()
    if not count or not indices.numel():
        return torch.zeros_like(candidates), {}
    anchor = int(indices[int(torch.randint(indices.numel(), (), generator=generator))])
    positions = ((scene.vox_center - scene.scene_center) / scene.scene_extent).detach().cpu()
    shape = "sphere" if bool(torch.randint(2, (), generator=generator)) else "cuboid"
    delta = positions[indices] - positions[anchor]
    if shape == "cuboid":
        aspect = torch.exp(torch.empty(3).uniform_(-0.7, 0.7, generator=generator))
        score = (delta.abs() / aspect).amax(dim=-1)
    else:
        score = torch.linalg.vector_norm(delta, dim=-1)
    tie = scene.paths.detach().cpu()[indices].to(torch.float64) * 1e-18
    order = torch.argsort(score.to(torch.float64) + tie, stable=True)
    selected = indices[order[:count]]
    result = torch.zeros_like(candidates)
    result[selected] = True
    radius = float(score[order[min(count - 1, order.numel() - 1)]])
    return result, {"shape": shape, "anchor_index": anchor, "radius": radius}


def _select_branch(
    scene: VoxelScene,
    desired_count: int,
    generator: torch.Generator,
) -> tuple[Tensor, dict[str, Any]]:
    paths = [int(value) for value in scene.paths.detach().cpu().tolist()]
    levels = [int(value) for value in scene.levels.detach().cpu().tolist()]
    branches: dict[tuple[int, int], list[int]] = {}
    for index, (path, level) in enumerate(zip(paths, levels)):
        for ancestor_level in range(1, level + 1):
            ancestor = truncate_octpath(path, level, ancestor_level)
            branches.setdefault((ancestor_level, ancestor), []).append(index)
    # Prefer an actual non-leaf branch near the sampled target size.
    options = [
        (abs(len(indices) - desired_count), level, path, indices)
        for (level, path), indices in branches.items()
        if len(indices) > 1
    ]
    if not options:
        result = torch.zeros(scene.num_voxels, dtype=torch.bool)
        return result, {"fallback": "no_branch"}
    best_distance = min(option[0] for option in options)
    closest = [option for option in options if option[0] == best_distance]
    chosen = closest[int(torch.randint(len(closest), (), generator=generator))]
    _, level, path, indices = chosen
    result = torch.zeros(scene.num_voxels, dtype=torch.bool)
    result[torch.tensor(indices, dtype=torch.long)] = True
    return result, {"ancestor_level": level, "ancestor_path": path}


def _select_planar(
    scene: VoxelScene,
    candidates: Tensor,
    count: int,
    generator: torch.Generator,
    cosine_threshold: float,
) -> tuple[Tensor, dict[str, Any]]:
    indices = torch.nonzero(candidates, as_tuple=False).flatten()
    if not count or not indices.numel():
        return torch.zeros_like(candidates), {}
    anchor = int(indices[int(torch.randint(indices.numel(), (), generator=generator))])
    positions = scene.vox_center.detach().cpu()
    normals = scene.voxel_normals
    if normals is None:
        normals = analytic_center_normal(gather_corner_logits(scene), scene.vox_size)
    normals = F.normalize(normals.detach().cpu(), dim=-1, eps=1e-8)
    anchor_normal = normals[anchor]
    cosine = (normals[indices] * anchor_normal).sum(dim=-1).abs()
    offset = ((positions[indices] - positions[anchor]) * anchor_normal).sum(dim=-1).abs()
    tolerance = float(scene.vox_size.detach().cpu()[indices].median()) * 1.5
    compatible = (cosine >= cosine_threshold) & (offset <= max(tolerance, 1e-8))
    pool = indices[compatible]
    if pool.numel() < count:
        pool = indices
    distance = torch.linalg.vector_norm(positions[pool] - positions[anchor], dim=-1)
    order = torch.argsort(distance, stable=True)
    selected = pool[order[:count]]
    result = torch.zeros_like(candidates)
    result[selected] = True
    return result, {"anchor_index": anchor, "plane_tolerance": tolerance}


def _evidence_column(
    scene: VoxelScene, alternatives: Sequence[str]
) -> tuple[Tensor | None, Tensor | None]:
    for name in alternatives:
        column = scene.evidence_column(name)
        if column is not None:
            valid = None
            for mask_name in (f"has_evidence_{name}", f"evidence_valid_{name}"):
                valid = scene.mask_column(mask_name)
                if valid is not None:
                    break
            if valid is None:
                valid = torch.isfinite(column)
            return column.detach().cpu(), valid.detach().cpu().bool()
    return None, None


def _rank_select(candidates: Tensor, values: Tensor, count: int, largest: bool) -> Tensor:
    indices = torch.nonzero(candidates & torch.isfinite(values), as_tuple=False).flatten()
    result = torch.zeros_like(candidates)
    if count and indices.numel():
        order = torch.argsort(values[indices], descending=largest, stable=True)
        result[indices[order[: min(count, indices.numel())]]] = True
    return result


def sample_structured_mask(
    scene: VoxelScene,
    config: MaskingConfig | None = None,
    *,
    family: MaskFamily | str | None = None,
    seed: int | None = None,
    generator: torch.Generator | None = None,
) -> StructuredMask:
    """Sample one deterministic structured mask from a scene."""

    config = config or MaskingConfig()
    rng, resolved_seed = _generator(seed, generator)
    selected_family = _mask_family(family) if family is not None else _choose_family(config, rng)
    candidates = _candidate_mask(scene)
    fraction = _uniform(rng, config.min_fraction, config.max_fraction)
    count = _target_count(int(candidates.sum()), fraction)
    parameters: dict[str, Any] = {"requested_fraction": fraction}

    if selected_family is MaskFamily.RANDOM_SURFACE:
        voxel_mask = _select_random(candidates, count, rng)
    elif selected_family is MaskFamily.SPATIAL_BLOCK:
        voxel_mask, extra = _select_block(scene, candidates, count, rng)
        parameters.update(extra)
    elif selected_family is MaskFamily.OCTREE_BRANCH:
        voxel_mask, extra = _select_branch(scene, count, rng)
        parameters.update(extra)
    elif selected_family is MaskFamily.PLANAR_REGION:
        voxel_mask, extra = _select_planar(
            scene, candidates, count, rng, config.planar_normal_cosine
        )
        parameters.update(extra)
    elif selected_family is MaskFamily.LOW_VISIBILITY:
        values, evidence_valid = _evidence_column(
            scene, ("visibility_count", "num_cameras", "camera_count")
        )
        observed_candidates = (
            None if evidence_valid is None else candidates & evidence_valid
        )
        if values is None or observed_candidates is None or not observed_candidates.any():
            if config.strict_evidence:
                raise ValueError("low-visibility masking requires visibility evidence")
            voxel_mask = _select_random(candidates, count, rng)
            parameters["fallback"] = "random_surface"
        else:
            voxel_mask = _rank_select(observed_candidates, values, count, largest=False)
    elif selected_family is MaskFamily.HIGH_PHOTOMETRIC_RESIDUAL:
        values, evidence_valid = _evidence_column(
            scene,
            (
                "photo_residual_mean",
                "photometric_residual",
                "photometric_residual_mean",
                "color_residual",
            ),
        )
        observed_candidates = (
            None if evidence_valid is None else candidates & evidence_valid
        )
        if values is None or observed_candidates is None or not observed_candidates.any():
            if config.strict_evidence:
                raise ValueError("photometric-residual masking requires residual evidence")
            voxel_mask = _select_random(candidates, count, rng)
            parameters["fallback"] = "random_surface"
        else:
            voxel_mask = _rank_select(observed_candidates, values, count, largest=True)
    elif selected_family is MaskFamily.COARSE_VOXEL:
        voxel_mask = _rank_select(
            candidates,
            scene.levels.detach().cpu().to(torch.float32),
            count,
            largest=False,
        )
    else:  # pragma: no cover - exhaustive enum guard.
        raise AssertionError(selected_family)
    if not bool(voxel_mask.any()) and count:
        voxel_mask = _select_random(candidates, count, rng)
        parameters["empty_fallback"] = "random_surface"
    n = scene.num_voxels

    def field(probability: float) -> Tensor:
        return voxel_mask & (torch.rand(n, generator=rng) < probability)

    corner_voxels = field(config.corner_probability)
    # Always hide geometry somewhere when a nonempty region was selected.
    if bool(voxel_mask.any()) and not bool(corner_voxels.any()):
        corner_voxels[torch.nonzero(voxel_mask, as_tuple=False)[0, 0]] = True
    result = StructuredMask(
        family=selected_family,
        voxel_mask=voxel_mask,
        corner_mask=corner_voxels[:, None].expand(-1, 8).clone(),
        normal_mask=field(config.normal_probability),
        appearance_mask=field(config.appearance_probability),
        depth_mask=field(config.depth_probability),
        photometric_mask=field(config.photometric_probability),
        neighbor_mask=field(config.neighbor_probability),
        seed=resolved_seed,
        parameters={
            **parameters,
            "actual_fraction": float(voxel_mask.float().mean()) if n else 0.0,
            "num_masked": int(voxel_mask.sum()),
        },
    )
    return result.to(scene.vox_center.device)


def apply_structured_mask(
    bundle: VoxelFeatureBundle,
    mask: StructuredMask,
    *,
    fill_value: float = 0.0,
    append_indicators: bool = True,
) -> VoxelFeatureBundle:
    """Hide selected modalities while retaining pose, size, and octree identity."""

    if mask.voxel_mask.shape[0] != bundle.features.shape[0]:
        raise ValueError("mask and feature bundle have different voxel counts")
    if mask.voxel_mask.device != bundle.features.device:
        mask = mask.to(bundle.features.device)
    features = bundle.features.clone()

    def hide(row_mask: Tensor, predicates: Sequence[str]) -> None:
        columns = [
            index
            for index, name in enumerate(bundle.names)
            if any(name.startswith(predicate) for predicate in predicates)
        ]
        if columns and bool(row_mask.any()):
            rows = torch.nonzero(row_mask, as_tuple=False).flatten()
            cols = torch.tensor(columns, dtype=torch.long, device=features.device)
            features[rows[:, None], cols[None, :]] = fill_value

    hide(mask.corner_mask.any(dim=-1), ("geom.corner_logit_", "geom.center_density", "geom.density_", "geom.max_corner_gradient"))
    hide(mask.normal_mask, ("geom.normal_",))
    hide(mask.appearance_mask, ("app.",))
    hide(mask.depth_mask, ("evidence.depth", "evidence.monocular_depth"))
    hide(
        mask.photometric_mask,
        (
            "evidence.photo_residual",
            "evidence.photometric",
            "evidence.color_residual",
            "evidence.multiview",
            "evidence.reprojection",
            "evidence.ncc",
        ),
    )
    hide(mask.neighbor_mask, ("struct.parent_density", "struct.sibling_", "struct.local_", "struct.same_level_"))
    names = bundle.names
    if append_indicators:
        field_masks = mask.field_masks
        indicators = torch.stack(
            [field_masks[name].to(features.dtype) for name in field_masks], dim=-1
        )
        features = torch.cat((features, indicators), dim=-1)
        names += tuple(f"masked.{name}" for name in field_masks)
    corners = bundle.corner_logits.clone()
    corners[mask.corner_mask] = fill_value
    normals = bundle.center_normals.clone()
    normals[mask.normal_mask] = fill_value
    masks = {name: value.clone() for name, value in bundle.masks.items()}
    masks["training_mask"] = mask.voxel_mask.clone()
    for name, value in mask.field_masks.items():
        masks[f"masked_{name}"] = value.clone()
    return VoxelFeatureBundle(features, names, masks, corners, normals)


# Readable aliases used by dataset configuration code.
generate_structured_mask = sample_structured_mask
apply_mask = apply_structured_mask
