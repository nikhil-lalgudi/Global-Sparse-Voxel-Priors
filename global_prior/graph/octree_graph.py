"""Typed construction of the Section 14 adaptive-octree graph."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from .neighbors import (
    build_same_level_knn_edges,
    build_sibling_edges,
    build_spatial_neighbor_edges,
    build_structural_edges,
)
from .parent_map import CoarseMap, build_coarse_map, build_parent_index


SPATIAL_EDGE = 0
SIBLING_EDGE = 1
CHILD_TO_PARENT_EDGE = 2
PARENT_TO_CHILD_EDGE = 3
SAME_LEVEL_KNN_EDGE = 4
STRUCTURAL_EDGE = 5
NUM_EDGE_TYPES = 6


@dataclass(frozen=True)
class OctreeGraph:
    """Fine graph and canonical fine-to-coarse assignment."""

    edge_index: Tensor
    edge_type: Tensor
    edge_attr: Tensor
    parent_index: Tensor
    coarse_index: Tensor
    coarse_paths: Tensor
    coarse_levels: Tensor
    coarse_counts: Tensor
    coarse_positions: Tensor
    coarse_sizes: Tensor

    def __post_init__(self) -> None:
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        edge_count = self.edge_index.shape[1]
        if self.edge_type.shape != (edge_count,):
            raise ValueError("edge_type must have shape [E]")
        if self.edge_attr.ndim != 2 or self.edge_attr.shape[0] != edge_count:
            raise ValueError("edge_attr must have shape [E, D_r]")
        n = self.parent_index.numel()
        if self.parent_index.shape != (n,) or self.coarse_index.shape != (n,):
            raise ValueError("parent_index and coarse_index must have shape [N]")
        coarse_count = self.coarse_paths.numel()
        if self.coarse_levels.shape != (coarse_count,) or self.coarse_counts.shape != (coarse_count,):
            raise ValueError("coarse key tensors must have matching shapes")
        if self.coarse_positions.shape != (coarse_count, 3):
            raise ValueError("coarse_positions must have shape [C, 3]")
        if self.coarse_sizes.shape != (coarse_count, 1):
            raise ValueError("coarse_sizes must have shape [C, 1]")
        if edge_count and (int(self.edge_type.min()) < 0 or int(self.edge_type.max()) >= NUM_EDGE_TYPES):
            raise ValueError(f"edge types must lie in [0, {NUM_EDGE_TYPES})")
        if self.edge_index.numel() and (
            int(self.edge_index.min()) < 0 or int(self.edge_index.max()) >= n
        ):
            raise IndexError("edge_index is out of range")

    @property
    def num_nodes(self) -> int:
        return int(self.parent_index.numel())

    @property
    def num_edges(self) -> int:
        return int(self.edge_type.numel())

    @property
    def num_coarse(self) -> int:
        return int(self.coarse_paths.numel())

    def to(self, device: torch.device | str) -> "OctreeGraph":
        values = {
            name: getattr(self, name).to(device)
            for name in self.__dataclass_fields__
        }
        return OctreeGraph(**values)


def _typed_edges(parts: list[tuple[Tensor, int]], device: torch.device) -> tuple[Tensor, Tensor]:
    triples: set[tuple[int, int, int]] = set()
    for edge_index, edge_type in parts:
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge components must have shape [2, E]")
        triples.update(
            (int(source), int(destination), edge_type)
            for source, destination in edge_index.T.detach().cpu().tolist()
            if source != destination
        )
    ordered = sorted(triples, key=lambda item: (item[2], item[0], item[1]))
    if not ordered:
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )
    edge_index = torch.tensor(
        [(source, destination) for source, destination, _ in ordered],
        dtype=torch.long,
        device=device,
    ).T.contiguous()
    edge_type = torch.tensor([kind for _, _, kind in ordered], dtype=torch.long, device=device)
    return edge_index, edge_type


def _edge_attributes(
    edge_index: Tensor,
    positions: Tensor,
    sizes: Tensor,
    levels: Tensor,
    normals: Tensor | None,
    corner_logits: Tensor | None,
) -> Tensor:
    if edge_index.shape[1] == 0:
        return torch.empty((0, 8), dtype=positions.dtype, device=positions.device)
    source, destination = edge_index.long()
    source_size = sizes[source].clamp_min(1e-12)
    relative = (positions[destination] - positions[source]) / source_size
    distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
    level_difference = (levels[destination] - levels[source]).to(positions.dtype).unsqueeze(-1)
    log_size_ratio = torch.log((sizes[destination] / source_size).clamp_min(1e-12))
    if normals is None:
        normal_cosine = torch.zeros_like(distance)
    else:
        unit_normals = F.normalize(normals, dim=-1, eps=1e-8)
        normal_cosine = (unit_normals[source] * unit_normals[destination]).sum(dim=-1, keepdim=True)
    if corner_logits is None:
        density_difference = torch.zeros_like(distance)
    else:
        center_logits = corner_logits.mean(dim=-1)
        center_density = torch.where(
            center_logits > 1.1,
            center_logits,
            torch.exp(0.909090909091 * center_logits - 0.904689820196),
        )
        density_difference = (center_density[destination] - center_density[source]).unsqueeze(-1)
    return torch.cat(
        (
            relative,
            distance,
            level_difference,
            log_size_ratio,
            normal_cosine,
            density_difference,
        ),
        dim=-1,
    )


def build_edge_attributes(
    edge_index: Tensor,
    positions: Tensor,
    sizes: Tensor,
    levels: Tensor,
    *,
    normals: Tensor | None = None,
    corner_logits: Tensor | None = None,
) -> Tensor:
    """Recompute relation features after masking or state corruption."""

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    n = positions.shape[0]
    if positions.shape != (n, 3) or sizes.reshape(-1, 1).shape != (n, 1):
        raise ValueError("positions and sizes must have shapes [N,3] and [N,1]")
    if levels.reshape(-1).shape != (n,):
        raise ValueError("levels must have one entry per voxel")
    if edge_index.numel() and (
        int(edge_index.min()) < 0 or int(edge_index.max()) >= n
    ):
        raise IndexError("edge_index is out of range")
    return _edge_attributes(
        edge_index,
        positions,
        sizes.reshape(-1, 1),
        levels.reshape(-1),
        normals,
        corner_logits,
    )


def _coarse_geometry(
    coarse: CoarseMap,
    positions: Tensor,
    sizes: Tensor,
    levels: Tensor,
) -> tuple[Tensor, Tensor]:
    coarse_positions = torch.zeros(
        (coarse.num_coarse, 3), dtype=positions.dtype, device=positions.device
    )
    coarse_sizes = torch.zeros(
        (coarse.num_coarse, 1), dtype=sizes.dtype, device=sizes.device
    )
    if coarse.num_coarse == 0:
        return coarse_positions, coarse_sizes
    coarse_positions.index_add_(0, coarse.index, positions)
    coarse_positions /= coarse.counts.to(positions.dtype).unsqueeze(-1).clamp_min(1)
    # A fixed-level ancestor has side length 2^(fine_level-coarse_level) times
    # a descendant's size.  Taking the maximum handles adaptive descendants and
    # voxels already coarser than the requested pooling level.
    level_gap = levels - coarse.levels[coarse.index]
    candidate_sizes = sizes * torch.pow(
        torch.tensor(2.0, dtype=sizes.dtype, device=sizes.device),
        level_gap.to(sizes.dtype),
    ).unsqueeze(-1)
    coarse_sizes.scatter_reduce_(
        0,
        coarse.index[:, None],
        candidate_sizes,
        reduce="amax",
        include_self=False,
    )
    return coarse_positions, coarse_sizes


def build_octree_graph(
    octpath: Tensor,
    octlevel: Tensor,
    vox_center: Tensor,
    vox_size: Tensor,
    *,
    normals: Tensor | None = None,
    corner_logits: Tensor | None = None,
    coarse_level: int | None = None,
    target_num_coarse: int = 512,
    knn_k: int = 0,
    include_edge_neighbors: bool = False,
    include_structural: bool = False,
    structural_max_neighbors: int = 4,
) -> OctreeGraph:
    """Build all MVP edge types and a canonical ancestor pooling map."""

    paths = torch.as_tensor(octpath).reshape(-1)
    levels = torch.as_tensor(octlevel, device=paths.device).reshape(-1).long()
    positions = torch.as_tensor(vox_center)
    sizes = torch.as_tensor(vox_size, device=positions.device).reshape(-1, 1)
    n = paths.numel()
    if levels.shape != (n,) or positions.shape != (n, 3) or sizes.shape != (n, 1):
        raise ValueError("octpath/level/center/size must have shapes [N], [N], [N,3], [N,1]")
    if paths.device != positions.device:
        raise ValueError("octree identities and voxel geometry must be on the same device")
    if not positions.is_floating_point() or not sizes.is_floating_point():
        raise TypeError("voxel centers and sizes must use floating dtypes")
    if bool((sizes <= 0).any()):
        raise ValueError("voxel sizes must be positive")
    if normals is not None and normals.shape != (n, 3):
        raise ValueError("normals must have shape [N, 3]")
    if corner_logits is not None and corner_logits.shape != (n, 8):
        raise ValueError("corner_logits must have shape [N, 8]")
    if target_num_coarse <= 0:
        raise ValueError("target_num_coarse must be positive")

    parent_index = build_parent_index(paths, levels)
    spatial = build_spatial_neighbor_edges(
        paths, levels, include_edge_neighbors=include_edge_neighbors
    )
    siblings = build_sibling_edges(paths, levels)
    children = torch.nonzero(parent_index >= 0, as_tuple=False).flatten()
    if children.numel():
        child_to_parent = torch.stack((children, parent_index[children]), dim=0)
        parent_to_child = child_to_parent.flip(0)
    else:
        child_to_parent = torch.empty((2, 0), dtype=torch.long, device=paths.device)
        parent_to_child = torch.empty((2, 0), dtype=torch.long, device=paths.device)
    knn = build_same_level_knn_edges(
        positions, levels, knn_k, octpath=paths
    )
    parts = [
        (spatial, SPATIAL_EDGE),
        (siblings, SIBLING_EDGE),
        (child_to_parent, CHILD_TO_PARENT_EDGE),
        (parent_to_child, PARENT_TO_CHILD_EDGE),
        (knn, SAME_LEVEL_KNN_EDGE),
    ]
    if include_structural:
        if normals is None:
            raise ValueError("normals are required when include_structural=True")
        structural = build_structural_edges(
            positions, normals, max_neighbors=structural_max_neighbors
        )
        parts.append((structural, STRUCTURAL_EDGE))
    edge_index, edge_type = _typed_edges(parts, paths.device)
    edge_attr = _edge_attributes(
        edge_index, positions, sizes, levels, normals, corner_logits
    )
    coarse = build_coarse_map(
        paths,
        levels,
        coarse_level,
        target_num_tokens=target_num_coarse,
    )
    coarse_positions, coarse_sizes = _coarse_geometry(coarse, positions, sizes, levels)
    return OctreeGraph(
        edge_index=edge_index,
        edge_type=edge_type,
        edge_attr=edge_attr,
        parent_index=parent_index,
        coarse_index=coarse.index,
        coarse_paths=coarse.paths,
        coarse_levels=coarse.levels,
        coarse_counts=coarse.counts,
        coarse_positions=coarse_positions,
        coarse_sizes=coarse_sizes,
    )


def build_scene_graph(
    scene: "VoxelScene",
    **kwargs: object,
) -> OctreeGraph:
    """Convenience wrapper that gathers corner logits from a :class:`VoxelScene`."""

    # Local imports avoid a graph -> data -> graph import cycle at module load.
    from global_prior.data.features import gather_corner_logits
    from global_prior.data.scene_format import VoxelScene

    if not isinstance(scene, VoxelScene):
        raise TypeError("scene must be a VoxelScene")
    if "normals" not in kwargs:
        kwargs["normals"] = scene.voxel_normals
    if "corner_logits" not in kwargs:
        kwargs["corner_logits"] = gather_corner_logits(scene)
    return build_octree_graph(
        scene.octpath,
        scene.octlevel,
        scene.vox_center,
        scene.vox_size,
        **kwargs,
    )


def attach_graph(scene: "VoxelScene", graph: OctreeGraph) -> "VoxelScene":
    """Return a scene copy containing a freshly built graph."""

    from global_prior.data.scene_format import VoxelScene

    if not isinstance(scene, VoxelScene):
        raise TypeError("scene must be a VoxelScene")
    if graph.num_nodes != scene.num_voxels:
        raise ValueError("graph node count does not match scene voxel count")
    return scene.replace(
        parent_index=graph.parent_index,
        coarse_ancestor_index=graph.coarse_index,
        edge_index=graph.edge_index,
        edge_type=graph.edge_type,
        edge_attr=graph.edge_attr,
    )
