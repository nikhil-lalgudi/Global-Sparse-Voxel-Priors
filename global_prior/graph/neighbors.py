"""Deterministic same-level spatial, KNN, and optional structural edges."""

from __future__ import annotations

from itertools import product

import torch
from torch import Tensor
import torch.nn.functional as F

from .parent_map import MAX_NUM_LEVELS, decode_octpaths, parent_octpath


FACE_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
)
EDGE_OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    offset
    for offset in product((-1, 0, 1), repeat=3)
    if sum(value != 0 for value in offset) == 2
)


def _empty_edges(device: torch.device) -> Tensor:
    return torch.empty((2, 0), dtype=torch.long, device=device)


def build_spatial_neighbor_edges(
    octpath: Tensor,
    octlevel: Tensor,
    *,
    cell_coordinates: Tensor | None = None,
    include_edge_neighbors: bool = False,
) -> Tensor:
    """Return directed face (and optionally edge) adjacency at equal levels."""

    paths = torch.as_tensor(octpath).reshape(-1)
    levels = torch.as_tensor(octlevel).reshape(-1)
    if paths.shape != levels.shape:
        raise ValueError("octpath and octlevel must have matching lengths")
    n = paths.numel()
    if cell_coordinates is None:
        cell_coordinates = decode_octpaths(paths, levels)
    coordinates = torch.as_tensor(cell_coordinates)
    if coordinates.shape != (n, 3):
        raise ValueError("cell_coordinates must have shape [N, 3]")
    if coordinates.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError("cell_coordinates must use an integer dtype")
    device = paths.device
    keys = [
        (int(level), int(x), int(y), int(z))
        for level, (x, y, z) in zip(
            levels.detach().cpu().tolist(), coordinates.detach().cpu().tolist()
        )
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("same-level cell coordinates must be unique")
    lookup = {key: index for index, key in enumerate(keys)}
    offsets = FACE_OFFSETS + (EDGE_OFFSETS if include_edge_neighbors else ())
    edges: list[tuple[int, int]] = []
    for source, (level, x, y, z) in enumerate(keys):
        for dx, dy, dz in offsets:
            destination = lookup.get((level, x + dx, y + dy, z + dz))
            if destination is not None:
                edges.append((source, destination))
    if not edges:
        return _empty_edges(device)
    edges.sort()
    return torch.tensor(edges, dtype=torch.long, device=device).T.contiguous()


def build_sibling_edges(octpath: Tensor, octlevel: Tensor) -> Tensor:
    """Return a directed clique among active children of every parent."""

    paths = torch.as_tensor(octpath).reshape(-1)
    levels = torch.as_tensor(octlevel).reshape(-1)
    if paths.shape != levels.shape:
        raise ValueError("octpath and octlevel must have matching lengths")
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for index, (path, level) in enumerate(
        zip(paths.detach().cpu().tolist(), levels.detach().cpu().tolist())
    ):
        path, level = int(path), int(level)
        parent = parent_octpath(path, level)
        # GeoSVR's level-one cells are the eight children of an implicit
        # virtual level-zero root. They are siblings even though level zero is
        # not an active rendered voxel.
        if parent is None and level == 1:
            parent = (0, 0)
        if parent is not None:
            parent_path, parent_level = parent
            shift = 3 * (MAX_NUM_LEVELS - level)
            # Store deepest child digit so ordering is independent of input order.
            child_digit = (path >> shift) & 0b111
            groups.setdefault((parent_level, parent_path), []).append((child_digit, index))
    edges: list[tuple[int, int]] = []
    for children in groups.values():
        children.sort()
        indices = [index for _, index in children]
        edges.extend((source, destination) for source in indices for destination in indices if source != destination)
    if not edges:
        return _empty_edges(paths.device)
    edges.sort()
    return torch.tensor(edges, dtype=torch.long, device=paths.device).T.contiguous()


def build_same_level_knn_edges(
    positions: Tensor,
    octlevel: Tensor,
    k: int,
    *,
    octpath: Tensor | None = None,
) -> Tensor:
    """Return directed KNN edges within levels with semantic tie breaking.

    This optional graph branch is quadratic within a level.  It is disabled in
    the MVP by default; callers should subsample or omit it for very large scenes.
    """

    if k < 0:
        raise ValueError("k cannot be negative")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape [N, 3]")
    levels = torch.as_tensor(octlevel, device=positions.device).reshape(-1)
    if levels.shape[0] != positions.shape[0]:
        raise ValueError("octlevel must have one entry per position")
    if k == 0 or positions.shape[0] < 2:
        return _empty_edges(positions.device)
    paths = None if octpath is None else torch.as_tensor(octpath).reshape(-1)
    if paths is not None and paths.shape != levels.shape:
        raise ValueError("octpath must have one entry per position")
    edges: list[tuple[int, int]] = []
    for level in sorted(set(int(value) for value in levels.detach().cpu().tolist())):
        indices = torch.nonzero(levels == level, as_tuple=False).flatten()
        if indices.numel() <= 1:
            continue
        points = positions[indices]
        distances = torch.cdist(points, points)
        index_list = indices.detach().cpu().tolist()
        path_list = paths[indices].detach().cpu().tolist() if paths is not None else None
        point_list = points.detach().cpu().tolist()
        for local_source, source in enumerate(index_list):
            candidates: list[tuple[float, tuple[float | int, ...], int]] = []
            for local_destination, destination in enumerate(index_list):
                if source == destination:
                    continue
                tie_key: tuple[float | int, ...]
                if path_list is not None:
                    tie_key = (int(path_list[local_destination]),)
                else:
                    tie_key = tuple(float(value) for value in point_list[local_destination])
                candidates.append(
                    (float(distances[local_source, local_destination]), tie_key, destination)
                )
            candidates.sort(key=lambda item: (item[0], item[1]))
            edges.extend((source, destination) for _, _, destination in candidates[:k])
    if not edges:
        return _empty_edges(positions.device)
    edges.sort()
    return torch.tensor(edges, dtype=torch.long, device=positions.device).T.contiguous()


def build_structural_edges(
    positions: Tensor,
    normals: Tensor,
    *,
    max_neighbors: int = 4,
    normal_cosine_threshold: float = 0.95,
    plane_offset_tolerance: float = 0.02,
    minimum_separation: float = 0.1,
) -> Tensor:
    """Optional nonlocal coplanar-match edges (disabled in the MVP)."""

    if positions.ndim != 2 or positions.shape[1] != 3 or normals.shape != positions.shape:
        raise ValueError("positions and normals must both have shape [N, 3]")
    if max_neighbors < 0:
        raise ValueError("max_neighbors cannot be negative")
    if not -1 <= normal_cosine_threshold <= 1:
        raise ValueError("normal_cosine_threshold must lie in [-1, 1]")
    if plane_offset_tolerance < 0 or minimum_separation < 0:
        raise ValueError("distance thresholds cannot be negative")
    n = positions.shape[0]
    if n < 2 or max_neighbors == 0:
        return _empty_edges(positions.device)
    unit_normals = F.normalize(normals, dim=-1, eps=1e-8)
    displacement = positions[None, :, :] - positions[:, None, :]
    distance = torch.linalg.vector_norm(displacement, dim=-1)
    cosine = unit_normals @ unit_normals.T
    plane_offset = (displacement * unit_normals[:, None, :]).sum(dim=-1).abs()
    valid = (
        (cosine >= normal_cosine_threshold)
        & (plane_offset <= plane_offset_tolerance)
        & (distance >= minimum_separation)
    )
    valid.fill_diagonal_(False)
    edges: list[tuple[int, int]] = []
    for source in range(n):
        destinations = torch.nonzero(valid[source], as_tuple=False).flatten().detach().cpu().tolist()
        destinations.sort(key=lambda destination: (float(distance[source, destination]), destination))
        edges.extend((source, destination) for destination in destinations[:max_neighbors])
    if not edges:
        return _empty_edges(positions.device)
    return torch.tensor(edges, dtype=torch.long, device=positions.device).T.contiguous()
