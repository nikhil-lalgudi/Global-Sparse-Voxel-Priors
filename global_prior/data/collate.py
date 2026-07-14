"""Variable-size sparse-scene samples and index-safe batch collation."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import Tensor

from .features import VoxelFeatureBundle, build_voxel_features
from .masking import StructuredMask, apply_structured_mask
from .masking import MaskFamily
from .scene_format import VoxelScene
from global_prior.graph.parent_map import build_coarse_map


@dataclass
class VoxelPriorSample:
    """One scene after feature construction and optional structured masking."""

    scene: VoxelScene
    voxel_features: Tensor
    feature_names: tuple[str, ...]
    masks: dict[str, Tensor]
    voxel_normals: Tensor
    corner_logits: Tensor
    structured_mask: StructuredMask | None = None

    def __post_init__(self) -> None:
        n = self.scene.num_voxels
        if self.voxel_features.ndim != 2 or self.voxel_features.shape[0] != n:
            raise ValueError("voxel_features must have shape [N, F]")
        if len(self.feature_names) != self.voxel_features.shape[1]:
            raise ValueError("feature_names must match voxel feature width")
        if self.voxel_normals.shape != (n, 3):
            raise ValueError("voxel_normals must have shape [N, 3]")
        if self.corner_logits.shape != (n, 8):
            raise ValueError("corner_logits must have shape [N, 8]")
        for name, value in self.masks.items():
            if value.shape != (n,) or value.dtype != torch.bool:
                raise ValueError(f"sample mask {name!r} must be boolean with shape [N]")


def make_voxel_prior_sample(
    scene: VoxelScene,
    *,
    structured_mask: StructuredMask | None = None,
    append_validity_masks: bool = True,
    append_mask_indicators: bool = True,
) -> VoxelPriorSample:
    """Build deterministic Section 6 inputs for one exported scene."""

    bundle = build_voxel_features(scene, append_validity_masks=append_validity_masks)
    sample_scene = scene
    if structured_mask is not None:
        bundle = apply_structured_mask(
            bundle, structured_mask, append_indicators=append_mask_indicators
        )
        # Relation attributes contain normal cosine and density difference.
        # Zero them on edges incident to a voxel whose corresponding modality
        # is hidden; otherwise the local MPNN can reconstruct masked values
        # directly from the supposedly masked edge feature.
        if scene.edge_attr.shape[1] >= 7 and scene.num_edges:
            edge_attr = scene.edge_attr.clone()
            source, destination = scene.edge_index.long()
            density_incident = structured_mask.corner_mask.any(dim=-1)
            normal_incident = structured_mask.normal_mask
            density_edges = density_incident[source] | density_incident[destination]
            normal_edges = normal_incident[source] | normal_incident[destination]
            normal_column, density_column = (
                (6, 7) if edge_attr.shape[1] >= 8 else (5, 6)
            )
            edge_attr[normal_edges, normal_column] = 0
            edge_attr[density_edges, density_column] = 0
            sample_scene = scene.replace(edge_attr=edge_attr)
    elif append_mask_indicators:
        # Keep training, validation, and runtime inference schemas identical.
        # Mask sampling is augmentation state, not a change in model input dim.
        zero = torch.zeros(scene.num_voxels, dtype=torch.bool, device=scene.vox_center.device)
        empty_mask = StructuredMask(
            family=MaskFamily.RANDOM_SURFACE,
            voxel_mask=zero,
            corner_mask=zero[:, None].expand(-1, 8).clone(),
            normal_mask=zero.clone(),
            appearance_mask=zero.clone(),
            depth_mask=zero.clone(),
            photometric_mask=zero.clone(),
            neighbor_mask=zero.clone(),
            seed=0,
            parameters={"empty": True},
        )
        bundle = apply_structured_mask(bundle, empty_mask, append_indicators=True)
    return VoxelPriorSample(
        scene=sample_scene,
        voxel_features=bundle.features,
        feature_names=bundle.names,
        masks=bundle.masks,
        voxel_normals=bundle.center_normals,
        corner_logits=bundle.corner_logits,
        structured_mask=structured_mask,
    )


@dataclass
class VoxelPriorBatch:
    """A disconnected union of variable-size scene graphs.

    The leading fields exactly match the Section 15 API.  Trailing fields make
    index offsets, targets, normals, and graph relation features explicit.
    """

    voxel_features: Tensor
    voxel_positions: Tensor
    voxel_levels: Tensor
    voxel_sizes: Tensor
    edge_index: Tensor
    edge_type: Tensor
    parent_index: Tensor
    coarse_index: Tensor
    vox_key: Tensor
    input_grid_logits: Tensor
    target_grid_logits: Tensor | None
    masks: dict[str, Tensor]
    edge_attr: Tensor | None = None
    batch_index: Tensor | None = None
    voxel_ptr: Tensor | None = None
    grid_ptr: Tensor | None = None
    coarse_ptr: Tensor | None = None
    scene_ids: tuple[str, ...] = ()
    feature_names: tuple[str, ...] = ()
    octpath: Tensor | None = None
    voxel_normals: Tensor | None = None
    target_normals: Tensor | None = None
    target_normal_mask: Tensor | None = None
    target_grid_mask: Tensor | None = None

    def __post_init__(self) -> None:
        n = self.voxel_features.shape[0]
        if self.voxel_features.ndim != 2:
            raise ValueError("voxel_features must have shape [N, F]")
        if self.voxel_positions.shape != (n, 3):
            raise ValueError("voxel_positions must have shape [N, 3]")
        if self.voxel_levels.shape not in {(n,), (n, 1)}:
            raise ValueError("voxel_levels must have shape [N] or [N, 1]")
        if self.voxel_sizes.shape not in {(n,), (n, 1)}:
            raise ValueError("voxel_sizes must have shape [N] or [N, 1]")
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        e = self.edge_index.shape[1]
        if self.edge_type.shape != (e,):
            raise ValueError("edge_type must have shape [E]")
        if self.parent_index.shape != (n,) or self.coarse_index.shape != (n,):
            raise ValueError("parent_index and coarse_index must have shape [N]")
        if self.vox_key.shape != (n, 8):
            raise ValueError("vox_key must have shape [N, 8]")
        if self.input_grid_logits.ndim != 2 or self.input_grid_logits.shape[1] != 1:
            raise ValueError("input_grid_logits must have shape [K, 1]")
        k = self.input_grid_logits.shape[0]
        if self.target_grid_logits is not None and self.target_grid_logits.shape != (k, 1):
            raise ValueError("target_grid_logits must have shape [K, 1]")
        if self.target_grid_mask is not None and self.target_grid_mask.shape not in {(k,), (k, 1)}:
            raise ValueError("target_grid_mask must have shape [K] or [K, 1]")
        if self.edge_attr is not None and (
            self.edge_attr.ndim != 2 or self.edge_attr.shape[0] != e
        ):
            raise ValueError("edge_attr must have shape [E, D_r]")
        if self.batch_index is not None and self.batch_index.shape != (n,):
            raise ValueError("batch_index must have shape [N]")
        if self.octpath is not None and self.octpath.shape not in {(n,), (n, 1)}:
            raise ValueError("octpath must have shape [N] or [N, 1]")
        if self.voxel_normals is not None and self.voxel_normals.shape != (n, 3):
            raise ValueError("voxel_normals must have shape [N, 3]")
        if self.target_normals is not None and self.target_normals.shape != (n, 3):
            raise ValueError("target_normals must have shape [N, 3]")
        if self.target_normal_mask is not None and self.target_normal_mask.shape != (n,):
            raise ValueError("target_normal_mask must have shape [N]")
        for name, mask in self.masks.items():
            if mask.shape[0] != n:
                raise ValueError(f"batch mask {name!r} must have N rows")
        if self.feature_names and len(self.feature_names) != self.voxel_features.shape[1]:
            raise ValueError("feature_names must match the feature width")
        if self.edge_index.numel() and (
            int(self.edge_index.min()) < 0 or int(self.edge_index.max()) >= n
        ):
            raise IndexError("edge_index is out of range")
        if self.vox_key.numel() and (
            int(self.vox_key.min()) < 0 or int(self.vox_key.max()) >= k
        ):
            raise IndexError("vox_key is out of range")
        if self.parent_index.numel() and (
            int(self.parent_index.min()) < -1 or int(self.parent_index.max()) >= n
        ):
            raise IndexError("parent_index is out of range")
        if self.coarse_index.numel() and int(self.coarse_index.min()) < 0:
            raise IndexError("coarse_index cannot be negative in a batch")

    @property
    def num_voxels(self) -> int:
        return int(self.voxel_features.shape[0])

    @property
    def num_grid_points(self) -> int:
        return int(self.input_grid_logits.shape[0])

    @property
    def num_scenes(self) -> int:
        if self.voxel_ptr is not None:
            return max(0, int(self.voxel_ptr.numel()) - 1)
        return len(self.scene_ids)

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> "VoxelPriorBatch":
        values: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                value = value.to(device=device, non_blocking=non_blocking)
            elif field.name == "masks":
                value = {
                    name: mask.to(device=device, non_blocking=non_blocking)
                    for name, mask in value.items()
                }
            values[field.name] = value
        return VoxelPriorBatch(**values)

    def pin_memory(self) -> "VoxelPriorBatch":
        values: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor) and value.device.type == "cpu":
                value = value.pin_memory()
            elif field.name == "masks":
                value = {
                    name: mask.pin_memory() if mask.device.type == "cpu" else mask
                    for name, mask in value.items()
                }
            values[field.name] = value
        return VoxelPriorBatch(**values)


def _canonical_coarse(scene: VoxelScene) -> tuple[Tensor, int]:
    coarse = scene.coarse_ancestor_index.long()
    if coarse.numel() and bool((coarse >= 0).all()):
        unique = sorted(set(int(value) for value in coarse.detach().cpu().tolist()))
        lookup = {value: index for index, value in enumerate(unique)}
        canonical = torch.tensor(
            [lookup[int(value)] for value in coarse.detach().cpu().tolist()],
            dtype=torch.long,
            device=coarse.device,
        )
        return canonical, len(unique)
    built = build_coarse_map(scene.octpath, scene.octlevel)
    return built.index, built.num_coarse


def voxel_prior_collate(
    samples: Sequence[VoxelPriorSample | VoxelScene],
) -> VoxelPriorBatch:
    """Collate scenes while offsetting voxel, grid, parent, edge, and coarse IDs."""

    if not samples:
        raise ValueError("cannot collate an empty sample list")
    canonical = [
        make_voxel_prior_sample(sample) if isinstance(sample, VoxelScene) else sample
        for sample in samples
    ]
    if not all(isinstance(sample, VoxelPriorSample) for sample in canonical):
        raise TypeError("samples must contain VoxelScene or VoxelPriorSample objects")
    feature_names = canonical[0].feature_names
    feature_width = canonical[0].voxel_features.shape[1]
    edge_width = canonical[0].scene.edge_attr.shape[1]
    for sample in canonical[1:]:
        if sample.feature_names != feature_names or sample.voxel_features.shape[1] != feature_width:
            raise ValueError("all samples in a batch must share an identical feature schema")
        if sample.scene.edge_attr.shape[1] != edge_width:
            raise ValueError("all samples in a batch must share an edge_attr width")

    voxel_counts = [sample.scene.num_voxels for sample in canonical]
    grid_counts = [sample.scene.num_grid_points for sample in canonical]
    voxel_ptr = torch.tensor([0, *torch.tensor(voxel_counts).cumsum(0).tolist()], dtype=torch.long)
    grid_ptr = torch.tensor([0, *torch.tensor(grid_counts).cumsum(0).tolist()], dtype=torch.long)
    coarse_parts: list[Tensor] = []
    coarse_counts: list[int] = []
    for sample in canonical:
        coarse, count = _canonical_coarse(sample.scene)
        coarse_parts.append(coarse)
        coarse_counts.append(count)
    coarse_ptr = torch.tensor([0, *torch.tensor(coarse_counts).cumsum(0).tolist()], dtype=torch.long)

    features: list[Tensor] = []
    positions: list[Tensor] = []
    levels: list[Tensor] = []
    sizes: list[Tensor] = []
    octpaths: list[Tensor] = []
    edge_indices: list[Tensor] = []
    edge_types: list[Tensor] = []
    edge_attrs: list[Tensor] = []
    parents: list[Tensor] = []
    coarse_indices: list[Tensor] = []
    vox_keys: list[Tensor] = []
    input_logits: list[Tensor] = []
    batch_indices: list[Tensor] = []
    normals: list[Tensor] = []
    for batch, sample in enumerate(canonical):
        scene = sample.scene
        voxel_offset = int(voxel_ptr[batch])
        grid_offset = int(grid_ptr[batch])
        coarse_offset = int(coarse_ptr[batch])
        features.append(sample.voxel_features)
        positions.append(scene.vox_center)
        levels.append(scene.octlevel)
        sizes.append(scene.vox_size)
        octpaths.append(scene.octpath)
        edge_indices.append(scene.edge_index.long() + voxel_offset)
        edge_types.append(scene.resolved_edge_type())
        edge_attrs.append(scene.edge_attr)
        parent = scene.parent_index.long().clone()
        parent[parent >= 0] += voxel_offset
        parents.append(parent)
        coarse_indices.append(coarse_parts[batch] + coarse_offset)
        vox_keys.append(scene.vox_key.long() + grid_offset)
        input_logits.append(scene.geo_grid_logits)
        batch_indices.append(
            torch.full((scene.num_voxels,), batch, dtype=torch.long, device=scene.vox_center.device)
        )
        normals.append(sample.voxel_normals)

    all_have_no_target = all(sample.scene.target_geo_grid_logits is None for sample in canonical)
    if all_have_no_target:
        target_grid_logits = None
        target_grid_mask = torch.zeros(sum(grid_counts), 1, dtype=torch.bool, device=input_logits[0].device)
    else:
        targets: list[Tensor] = []
        target_masks: list[Tensor] = []
        for sample in canonical:
            scene = sample.scene
            if scene.target_geo_grid_logits is None:
                targets.append(torch.zeros_like(scene.geo_grid_logits))
                target_masks.append(
                    torch.zeros((scene.num_grid_points, 1), dtype=torch.bool, device=scene.geo_grid_logits.device)
                )
            else:
                targets.append(scene.target_geo_grid_logits)
                explicit = scene.target_grid_mask
                target_masks.append(
                    explicit.bool()
                    if explicit is not None
                    else torch.ones((scene.num_grid_points, 1), dtype=torch.bool, device=scene.geo_grid_logits.device)
                )
        target_grid_logits = torch.cat(targets, dim=0)
        target_grid_mask = torch.cat(target_masks, dim=0)

    all_have_no_normals = all(sample.scene.target_normals is None for sample in canonical)
    if all_have_no_normals:
        target_normals = None
        target_normal_mask = torch.zeros(sum(voxel_counts), dtype=torch.bool, device=features[0].device)
    else:
        target_normal_parts: list[Tensor] = []
        target_normal_masks: list[Tensor] = []
        for sample in canonical:
            target = sample.scene.target_normals
            if target is None:
                target_normal_parts.append(torch.zeros_like(sample.voxel_normals))
                target_normal_masks.append(
                    torch.zeros(sample.scene.num_voxels, dtype=torch.bool, device=sample.voxel_normals.device)
                )
            else:
                target_normal_parts.append(target)
                target_normal_masks.append(
                    torch.isfinite(target).all(dim=-1)
                    & (torch.linalg.vector_norm(target, dim=-1) > 1e-8)
                )
        target_normals = torch.cat(target_normal_parts, dim=0)
        target_normal_mask = torch.cat(target_normal_masks, dim=0)

    all_mask_names = sorted({name for sample in canonical for name in sample.masks})
    collated_masks: dict[str, Tensor] = {}
    for name in all_mask_names:
        parts = [
            sample.masks.get(
                name,
                torch.zeros(sample.scene.num_voxels, dtype=torch.bool, device=sample.voxel_features.device),
            )
            for sample in canonical
        ]
        collated_masks[name] = torch.cat(parts, dim=0)
    collated_masks["target_normal_valid"] = target_normal_mask

    return VoxelPriorBatch(
        voxel_features=torch.cat(features, dim=0),
        voxel_positions=torch.cat(positions, dim=0),
        voxel_levels=torch.cat(levels, dim=0),
        voxel_sizes=torch.cat(sizes, dim=0),
        edge_index=torch.cat(edge_indices, dim=1),
        edge_type=torch.cat(edge_types, dim=0),
        parent_index=torch.cat(parents, dim=0),
        coarse_index=torch.cat(coarse_indices, dim=0),
        vox_key=torch.cat(vox_keys, dim=0),
        input_grid_logits=torch.cat(input_logits, dim=0),
        target_grid_logits=target_grid_logits,
        masks=collated_masks,
        edge_attr=torch.cat(edge_attrs, dim=0),
        batch_index=torch.cat(batch_indices, dim=0),
        voxel_ptr=voxel_ptr.to(features[0].device),
        grid_ptr=grid_ptr.to(features[0].device),
        coarse_ptr=coarse_ptr.to(features[0].device),
        scene_ids=tuple(sample.scene.scene_id for sample in canonical),
        feature_names=feature_names,
        octpath=torch.cat(octpaths, dim=0),
        voxel_normals=torch.cat(normals, dim=0),
        target_normals=target_normals,
        target_normal_mask=target_normal_mask,
        target_grid_mask=target_grid_mask,
    )


collate_voxel_scenes = voxel_prior_collate
collate_voxel_prior_batches = voxel_prior_collate
collate_voxel_batches = voxel_prior_collate
