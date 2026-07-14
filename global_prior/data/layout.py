"""Evidence transfer and graph invalidation across adaptive layout changes."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import torch
from torch import Tensor

from .scene_format import VoxelScene
from global_prior.graph.parent_map import truncate_octpath


def layout_signature(octpath: Tensor, octlevel: Tensor) -> str:
    """Stable content signature for layout-change detection."""

    paths = octpath.detach().cpu().reshape(-1).to(torch.int64).contiguous()
    levels = octlevel.detach().cpu().reshape(-1).to(torch.int64).contiguous()
    if paths.shape != levels.shape:
        raise ValueError("octpath and octlevel must have matching lengths")
    digest = hashlib.sha256()
    digest.update(paths.numpy().tobytes())
    digest.update(levels.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class LayoutTransferResult:
    scene: VoxelScene
    source_kind: Tensor
    exact_count: int
    parent_count: int
    pooled_children_count: int
    uninitialized_count: int

    # source_kind codes make audits easy without storing Python strings per voxel.
    UNINITIALIZED = 0
    EXACT = 1
    PARENT = 2
    POOLED_CHILDREN = 3


def _identity(scene: VoxelScene) -> list[tuple[int, int]]:
    return [
        (int(path), int(level))
        for path, level in zip(
            scene.paths.detach().cpu().tolist(),
            scene.levels.detach().cpu().tolist(),
            strict=True,
        )
    ]


def transfer_layout_evidence(
    old_scene: VoxelScene,
    new_scene: VoxelScene,
    *,
    initialize_children_from_parent: bool = True,
    pool_pruned_children: bool = True,
) -> LayoutTransferResult:
    """Transfer cached EMA evidence by exact key, parent, or pooled descendants."""

    if old_scene.evidence_names != new_scene.evidence_names:
        raise ValueError("old and new scenes must share an evidence schema")
    if old_scene.mask_names != new_scene.mask_names:
        raise ValueError("old and new scenes must share a validity-mask schema")
    old_keys, new_keys = _identity(old_scene), _identity(new_scene)
    old_lookup = {key: index for index, key in enumerate(old_keys)}
    evidence = torch.zeros_like(new_scene.token_evidence)
    valid_masks = torch.zeros_like(new_scene.valid_masks)
    source = torch.zeros(new_scene.num_voxels, dtype=torch.uint8, device=new_scene.vox_center.device)

    for new_index, (new_path, new_level) in enumerate(new_keys):
        old_index = old_lookup.get((new_path, new_level))
        kind = LayoutTransferResult.EXACT
        source_indices: list[int] = []
        if old_index is not None:
            source_indices = [old_index]
        elif initialize_children_from_parent:
            level = new_level
            while level > 1:
                ancestor_level = level - 1
                ancestor_path = truncate_octpath(new_path, new_level, ancestor_level)
                old_index = old_lookup.get((ancestor_path, ancestor_level))
                if old_index is not None:
                    source_indices = [old_index]
                    kind = LayoutTransferResult.PARENT
                    break
                level -= 1
        if not source_indices and pool_pruned_children:
            source_indices = [
                index
                for index, (old_path, old_level) in enumerate(old_keys)
                if old_level > new_level
                and truncate_octpath(old_path, old_level, new_level) == new_path
            ]
            if source_indices:
                kind = LayoutTransferResult.POOLED_CHILDREN
        if not source_indices:
            continue
        indices = torch.tensor(source_indices, dtype=torch.long, device=old_scene.token_evidence.device)
        evidence[new_index] = old_scene.token_evidence[indices].mean(dim=0).to(evidence)
        # A pooled statistic is valid only when at least one contributing child
        # had the modality; this avoids silently treating missing values as data.
        valid_masks[new_index] = old_scene.valid_masks[indices].bool().any(dim=0).to(valid_masks.dtype).to(valid_masks.device)
        source[new_index] = kind

    metadata = dict(new_scene.metadata)
    metadata.update(
        {
            "layout_signature": layout_signature(new_scene.octpath, new_scene.octlevel),
            "previous_layout_signature": layout_signature(old_scene.octpath, old_scene.octlevel),
        }
    )
    transferred = new_scene.replace(
        token_evidence=evidence,
        valid_masks=valid_masks,
        metadata=metadata,
    )
    counts = torch.bincount(source.long().cpu(), minlength=4)
    return LayoutTransferResult(
        scene=transferred,
        source_kind=source,
        exact_count=int(counts[LayoutTransferResult.EXACT]),
        parent_count=int(counts[LayoutTransferResult.PARENT]),
        pooled_children_count=int(counts[LayoutTransferResult.POOLED_CHILDREN]),
        uninitialized_count=int(counts[LayoutTransferResult.UNINITIALIZED]),
    )


def invalidate_scene_graph(scene: VoxelScene) -> VoxelScene:
    """Clear stale graph tensors immediately after a detected layout mutation."""

    n = scene.num_voxels
    return scene.replace(
        parent_index=torch.full((n,), -1, dtype=torch.long, device=scene.vox_center.device),
        coarse_ancestor_index=torch.full((n,), -1, dtype=torch.long, device=scene.vox_center.device),
        edge_index=torch.empty((2, 0), dtype=torch.long, device=scene.vox_center.device),
        edge_type=torch.empty(0, dtype=torch.long, device=scene.vox_center.device),
        edge_attr=torch.empty(
            (0, scene.edge_attr.shape[1]),
            dtype=scene.edge_attr.dtype,
            device=scene.edge_attr.device,
        ),
    )


def rebuild_scene_graph(scene: VoxelScene, **graph_options: object) -> VoxelScene:
    """Rebuild every cached relation after pruning or subdivision."""

    from global_prior.graph.octree_graph import attach_graph, build_scene_graph

    return attach_graph(scene, build_scene_graph(scene, **graph_options))
