"""Deterministic construction of Section 6 voxel tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F

from .scene_format import VoxelScene
from global_prior.graph.parent_map import parent_octpath


REQUIRED_MASK_NAMES = (
    "has_normal",
    "has_depth_prior",
    "has_multiview",
    "has_visibility",
    "is_surface_candidate",
    "is_inside_bound",
)


@dataclass
class VoxelFeatureBundle:
    """A named feature matrix plus inputs that require specialized masking."""

    features: Tensor
    names: tuple[str, ...]
    masks: dict[str, Tensor]
    corner_logits: Tensor
    center_normals: Tensor

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise ValueError("features must have shape [N, F]")
        n, width = self.features.shape
        if len(self.names) != width or len(set(self.names)) != width:
            raise ValueError("feature names must be unique and match the feature width")
        if self.corner_logits.shape != (n, 8):
            raise ValueError("corner_logits must have shape [N, 8]")
        if self.center_normals.shape != (n, 3):
            raise ValueError("center_normals must have shape [N, 3]")
        for name, mask in self.masks.items():
            if mask.shape != (n,):
                raise ValueError(f"mask {name!r} must have shape [N]")
            if mask.dtype != torch.bool:
                raise TypeError(f"mask {name!r} must be boolean")

    def indices(self, names: Sequence[str]) -> list[int]:
        lookup = {name: index for index, name in enumerate(self.names)}
        return [lookup[name] for name in names if name in lookup]


def gather_corner_logits(scene: VoxelScene) -> Tensor:
    """Gather the eight shared grid logits belonging to every active voxel."""

    return scene.geo_grid_logits[:, 0][scene.vox_key.to(dtype=torch.long)]


def analytic_center_normal(corner_logits: Tensor, voxel_sizes: Tensor, eps: float = 1e-8) -> Tensor:
    """Approximate the trilinear density normal at each voxel center.

    Corner ordering is the conventional lexicographic ``(x, y, z)`` ordering:
    000, 001, 010, 011, 100, 101, 110, 111.  The sign is chosen as the negative
    density gradient, matching an outward normal when density grows inward.
    """

    if corner_logits.ndim != 2 or corner_logits.shape[1] != 8:
        raise ValueError("corner_logits must have shape [N, 8]")
    sizes = voxel_sizes.reshape(-1, 1).to(dtype=corner_logits.dtype)
    if sizes.shape[0] != corner_logits.shape[0] or bool((sizes <= 0).any()):
        raise ValueError("voxel_sizes must contain one positive value per voxel")
    dx = corner_logits[:, 4:].mean(dim=1) - corner_logits[:, :4].mean(dim=1)
    dy = corner_logits[:, [2, 3, 6, 7]].mean(dim=1) - corner_logits[:, [0, 1, 4, 5]].mean(dim=1)
    dz = corner_logits[:, 1::2].mean(dim=1) - corner_logits[:, 0::2].mean(dim=1)
    gradient = torch.stack((dx, dy, dz), dim=-1) / sizes
    norm = torch.linalg.vector_norm(gradient, dim=-1, keepdim=True)
    normal = -gradient / norm.clamp_min(eps)
    return torch.where(norm > eps, normal, torch.zeros_like(normal))


def exp_linear_11(logits: Tensor) -> Tensor:
    """CPU-safe copy of GeoSVR's strictly positive density activation."""

    return torch.where(
        logits > 1.1,
        logits,
        torch.exp(0.909090909091 * logits - 0.904689820196),
    )


def _named_mask(scene: VoxelScene, names: Sequence[str]) -> Tensor | None:
    for name in names:
        value = scene.mask_column(name)
        if value is not None:
            return value
    return None


def _named_evidence(scene: VoxelScene, names: Sequence[str]) -> Tensor | None:
    for name in names:
        value = scene.evidence_column(name)
        if value is not None:
            return value
    return None


def _safe_level_feature(levels: Tensor, dtype: torch.dtype) -> Tensor:
    levels_float = levels.to(dtype=dtype)
    if levels_float.numel() == 0:
        return levels_float
    low, high = levels_float.min(), levels_float.max()
    return (levels_float - low) / (high - low).clamp_min(1)


def _structural_features(
    scene: VoxelScene,
    center_density: Tensor,
    normals: Tensor,
) -> tuple[Tensor, tuple[str, ...]]:
    n = scene.num_voxels
    dtype = center_density.dtype
    device = center_density.device
    parent_density = torch.zeros(n, dtype=dtype, device=device)
    sibling_density = torch.zeros_like(parent_density)
    sibling_count = torch.zeros_like(parent_density)
    valid_parent = scene.parent_index >= 0
    if bool(valid_parent.any()):
        parent_density[valid_parent] = center_density[scene.parent_index[valid_parent].long()]

    groups: dict[tuple[int, int], list[int]] = {}
    paths = scene.paths.detach().cpu().tolist()
    levels = scene.levels.detach().cpu().tolist()
    for index, (path, level) in enumerate(zip(paths, levels)):
        parent = parent_octpath(int(path), int(level))
        if parent is None:
            continue
        parent_path, parent_level = parent
        groups.setdefault((parent_level, parent_path), []).append(index)
    for indices in groups.values():
        if len(indices) <= 1:
            continue
        idx = torch.tensor(indices, dtype=torch.long, device=device)
        total = center_density[idx].sum()
        sibling_density[idx] = (total - center_density[idx]) / (len(indices) - 1)
        sibling_count[idx] = float(len(indices) - 1)

    neighbor_count = torch.zeros(n, dtype=dtype, device=device)
    normal_agreement_sum = torch.zeros_like(neighbor_count)
    normal_agreement_count = torch.zeros_like(neighbor_count)
    planarity = torch.zeros_like(neighbor_count)
    edge_types = scene.resolved_edge_type()
    spatial = edge_types == 0
    if bool(spatial.any()):
        src = scene.edge_index[0, spatial].long()
        dst = scene.edge_index[1, spatial].long()
        ones = torch.ones(src.shape[0], dtype=dtype, device=device)
        neighbor_count.index_add_(0, src, ones)
        cosine = F.cosine_similarity(normals[src], normals[dst], dim=-1, eps=1e-8)
        normal_agreement_sum.index_add_(0, src, cosine)
        normal_agreement_count.index_add_(0, src, ones)
        # Batched covariance accumulation avoids the O(N*E) source-filter loop
        # that becomes prohibitive for 50k+ fine-token scenes.
        relative = scene.vox_center[dst] - scene.vox_center[src]
        outer = relative.unsqueeze(-1) * relative.unsqueeze(-2)
        covariance = torch.zeros(n, 3, 3, dtype=relative.dtype, device=device)
        covariance.index_add_(0, src, outer)
        enough_neighbors = neighbor_count >= 3
        if bool(enough_neighbors.any()):
            covariance[enough_neighbors] /= neighbor_count[enough_neighbors, None, None]
            eigenvalues = torch.linalg.eigvalsh(
                covariance[enough_neighbors]
            ).clamp_min(0)
            planarity[enough_neighbors] = 1 - eigenvalues[:, 0] / eigenvalues.sum(
                dim=-1
            ).clamp_min(1e-8)
    normal_agreement = normal_agreement_sum / normal_agreement_count.clamp_min(1)

    values = torch.stack(
        (
            valid_parent.to(dtype),
            parent_density,
            sibling_density,
            sibling_count,
            neighbor_count,
            normal_agreement,
            planarity,
        ),
        dim=-1,
    )
    names = (
        "struct.has_active_parent",
        "struct.parent_density",
        "struct.sibling_density_mean",
        "struct.sibling_count",
        "struct.same_level_neighbor_count",
        "struct.local_normal_agreement",
        "struct.local_planarity",
    )
    return values, names


def build_voxel_features(
    scene: VoxelScene,
    *,
    append_validity_masks: bool = True,
) -> VoxelFeatureBundle:
    """Build a compact core token from geometry, appearance, evidence, and pose.

    Every absent modality is accompanied by a binary validity feature and also
    returned in ``bundle.masks``.  No scene-dependent learned projection occurs
    here; high-order spherical harmonics are expected to be compressed by the
    exporter into ``scene.sh_summary``.
    """

    scene.validate()
    n = scene.num_voxels
    dtype = scene.geo_grid_logits.dtype
    device = scene.geo_grid_logits.device
    corners = gather_corner_logits(scene)
    # Normalized inputs retain their standardized corner values as token
    # features, but physical density summaries are computed in raw logit space.
    density_mean = float(scene.metadata.get("density_normalization_mean", 0.0))
    density_std = float(scene.metadata.get("density_normalization_std", 1.0))
    physical_corners = corners * density_std + density_mean
    derived_normals = analytic_center_normal(physical_corners, scene.vox_size)
    normals = scene.voxel_normals if scene.voxel_normals is not None else derived_normals
    normals = F.normalize(normals, dim=-1, eps=1e-8)
    corner_density = exp_linear_11(physical_corners)
    density_center_logit = physical_corners.mean(dim=-1)
    density_center = exp_linear_11(density_center_logit)
    density_range = corner_density.max(dim=-1).values - corner_density.min(dim=-1).values
    density_variance = corner_density.var(dim=-1, unbiased=False)
    gradient_magnitude = torch.linalg.vector_norm(
        -normals * density_range.unsqueeze(-1) / scene.vox_size.clamp_min(1e-8), dim=-1
    )
    inside = _named_mask(scene, ("is_inside_bound", "is_inside_scene"))
    if inside is None:
        normalized = (scene.vox_center - scene.scene_center) / scene.scene_extent
        inside = (normalized.abs() <= 0.5 + 1e-6).all(dim=-1)

    exported_surface = _named_mask(scene, ("is_surface_candidate",))
    opacity_proxy = 1.0 - torch.exp(-density_center * scene.vox_size[:, 0])
    surface_candidate = exported_surface if exported_surface is not None else opacity_proxy > 1e-3

    geometry = torch.cat(
        (
            corners,
            density_center[:, None],
            normals,
            scene.vox_size.to(dtype),
            scene.octlevel.to(dtype),
            density_range[:, None],
            density_variance[:, None],
            gradient_magnitude[:, None],
            surface_candidate.to(dtype)[:, None],
            inside.to(dtype)[:, None],
        ),
        dim=-1,
    )
    geometry_names = tuple(f"geom.corner_logit_{index}" for index in range(8)) + (
        "geom.center_density",
        "geom.normal_x",
        "geom.normal_y",
        "geom.normal_z",
        "geom.voxel_size",
        "geom.octree_level",
        "geom.density_range",
        "geom.density_variance",
        "geom.max_corner_gradient",
        "geom.surface_candidate",
        "geom.inside_bound",
    )

    appearance_names = ("app.sh0_r", "app.sh0_g", "app.sh0_b") + tuple(
        f"app.sh_summary_{index}" for index in range(scene.sh_summary.shape[1])
    )
    appearance = torch.cat((scene.sh0.to(dtype), scene.sh_summary.to(dtype)), dim=-1)

    structural, structural_names = _structural_features(scene, density_center, normals)
    if scene.evidence_names:
        evidence_names = tuple(f"evidence.{name}" for name in scene.evidence_names)
    else:
        evidence_names = tuple(
            f"evidence.feature_{index}" for index in range(scene.token_evidence.shape[1])
        )

    normalized_position = (scene.vox_center - scene.scene_center) / scene.scene_extent
    normalized_size = scene.vox_size / scene.scene_extent
    normalized_level = _safe_level_feature(scene.levels, dtype)
    # Remainders avoid precision loss from casting a long Morton key directly.
    path_float = torch.remainder(scene.paths, 104729).to(dtype) / 104729.0
    angle = path_float * (2 * torch.pi)
    log_normalized_size = torch.log(normalized_size.clamp_min(1e-12)).to(dtype)
    if scene.metadata.get("normalization_version") is not None:
        log_size_mean = torch.as_tensor(
            scene.metadata.get("log_size_mean", 0.0),
            dtype=dtype,
            device=device,
        )
        log_size_std = torch.as_tensor(
            scene.metadata.get("log_size_std", 1.0),
            dtype=dtype,
            device=device,
        ).clamp_min(1e-8)
        log_normalized_size = (log_normalized_size - log_size_mean) / log_size_std
    positional = torch.cat(
        (
            normalized_position.to(dtype),
            log_normalized_size,
            normalized_level[:, None],
            torch.sin(angle)[:, None],
            torch.cos(angle)[:, None],
            torch.linalg.vector_norm(normalized_position, dim=-1, keepdim=True).to(dtype),
        ),
        dim=-1,
    )
    positional_names = (
        "pos.center_x",
        "pos.center_y",
        "pos.center_z",
        "pos.log_voxel_size",
        "pos.normalized_level",
        "pos.octpath_sin",
        "pos.octpath_cos",
        "pos.distance_to_scene_center",
    )

    has_normal = _named_mask(scene, ("has_normal",))
    if has_normal is None:
        has_normal = torch.linalg.vector_norm(normals, dim=-1) > 1e-8
    has_depth = _named_mask(scene, ("has_depth_prior", "has_depth"))
    if has_depth is None:
        depth = _named_evidence(scene, ("depth_residual", "depth_disagreement"))
        has_depth = torch.isfinite(depth) if depth is not None else torch.zeros(n, dtype=torch.bool, device=device)
    has_multiview = _named_mask(scene, ("has_multiview", "has_ncc"))
    if has_multiview is None:
        valid_ncc = _named_evidence(scene, ("valid_ncc_count", "ncc_valid_count"))
        has_multiview = valid_ncc > 0 if valid_ncc is not None else torch.zeros(n, dtype=torch.bool, device=device)
    has_visibility = _named_mask(scene, ("has_visibility",))
    if has_visibility is None:
        visibility = _named_evidence(scene, ("visibility_count", "num_cameras"))
        has_visibility = visibility > 0 if visibility is not None else torch.zeros(n, dtype=torch.bool, device=device)
    surface = surface_candidate
    masks = {
        "has_normal": has_normal.bool(),
        "has_depth_prior": has_depth.bool(),
        "has_multiview": has_multiview.bool(),
        "has_visibility": has_visibility.bool(),
        "is_surface_candidate": surface.bool(),
        "is_inside_bound": inside.bool(),
    }
    for index, name in enumerate(scene.mask_names):
        masks.setdefault(name, scene.valid_masks[:, index].bool())

    feature_parts = [
        geometry,
        appearance,
        structural,
        scene.token_evidence.to(dtype),
        positional,
    ]
    names = geometry_names + appearance_names + structural_names + evidence_names + positional_names
    if append_validity_masks:
        ordered_masks = list(REQUIRED_MASK_NAMES) + sorted(set(masks) - set(REQUIRED_MASK_NAMES))
        feature_parts.append(torch.stack([masks[name].to(dtype) for name in ordered_masks], dim=-1))
        names += tuple(f"valid.{name}" for name in ordered_masks)
    features = torch.cat(feature_parts, dim=-1) if feature_parts else torch.empty((n, 0), device=device)
    return VoxelFeatureBundle(features, names, masks, corners, normals)


def mask_feature_columns(
    bundle: VoxelFeatureBundle,
    voxel_mask: Tensor,
    prefixes: Sequence[str],
    *,
    fill_value: float = 0.0,
) -> VoxelFeatureBundle:
    """Return a copy with selected named modalities hidden on masked voxels."""

    if voxel_mask.shape != (bundle.features.shape[0],) or voxel_mask.dtype != torch.bool:
        raise ValueError("voxel_mask must be boolean with shape [N]")
    selected = [
        index
        for index, name in enumerate(bundle.names)
        if any(name.startswith(prefix) for prefix in prefixes)
    ]
    features = bundle.features.clone()
    if selected and bool(voxel_mask.any()):
        rows = voxel_mask.nonzero(as_tuple=False).flatten()
        columns = torch.tensor(selected, dtype=torch.long, device=features.device)
        features[rows[:, None], columns[None, :]] = fill_value
    return VoxelFeatureBundle(
        features=features,
        names=bundle.names,
        masks={name: value.clone() for name, value in bundle.masks.items()},
        corner_logits=bundle.corner_logits.clone(),
        center_normals=bundle.center_normals.clone(),
    )
