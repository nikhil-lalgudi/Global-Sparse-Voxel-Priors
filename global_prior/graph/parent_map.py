"""Octree path decoding and deterministic parent/coarse ancestor maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor


MAX_NUM_LEVELS = 16


def _vectors(octpath: Tensor, octlevel: Tensor) -> tuple[Tensor, Tensor]:
    paths = torch.as_tensor(octpath).reshape(-1)
    levels = torch.as_tensor(octlevel).reshape(-1)
    if paths.shape != levels.shape:
        raise ValueError("octpath and octlevel must contain the same number of entries")
    if paths.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError("octpath must use an integer dtype")
    if levels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError("octlevel must use an integer dtype")
    paths = paths.to(dtype=torch.long)
    levels = levels.to(dtype=torch.long)
    if bool((paths < 0).any()):
        raise ValueError("octree paths cannot be negative")
    if levels.numel() and bool(((levels < 1) | (levels > MAX_NUM_LEVELS)).any()):
        raise ValueError(f"GeoSVR octree levels must lie in [1, {MAX_NUM_LEVELS}]")
    if paths.numel() and bool((paths >= (1 << (3 * MAX_NUM_LEVELS))).any()):
        raise ValueError("GeoSVR octree paths cannot exceed 48 bits")
    if paths.numel():
        shifts = 3 * (MAX_NUM_LEVELS - levels)
        canonical = torch.bitwise_left_shift(torch.bitwise_right_shift(paths, shifts), shifts)
        if not bool(torch.equal(paths, canonical)):
            raise ValueError("GeoSVR octree paths must be left-aligned with zero unused bits")
    return paths, levels


def truncate_octpath(path: int, level: int, target_level: int) -> int:
    """Truncate a left-aligned 48-bit GeoSVR path to ``target_level``."""

    path, level, target_level = int(path), int(level), int(target_level)
    if path < 0 or level < 1 or level > MAX_NUM_LEVELS or target_level < 0:
        raise ValueError("invalid GeoSVR path or level")
    if target_level > level:
        raise ValueError("target_level cannot be finer than level")
    if target_level == 0:
        return 0
    shift = 3 * (MAX_NUM_LEVELS - target_level)
    return (path >> shift) << shift


def parent_octpath(path: int, level: int) -> tuple[int, int] | None:
    """Return ``(parent_path, parent_level)`` or ``None`` for a root cell."""

    if int(level) <= 1:
        return None
    return truncate_octpath(path, level, int(level) - 1), int(level) - 1


def decode_octpath(path: int, level: int) -> tuple[int, int, int]:
    """Decode a left-aligned GeoSVR path into integer XYZ coordinates.

    GeoSVR child bits are x=``0b100``, y=``0b010``, z=``0b001``.
    """

    path, level = int(path), int(level)
    if path < 0 or level < 1 or level > MAX_NUM_LEVELS:
        raise ValueError("invalid GeoSVR path or level")
    shift = 3 * (MAX_NUM_LEVELS - level)
    if ((path >> shift) << shift) != path:
        raise ValueError("path is not left-aligned for its level")
    tail = path >> shift
    x = y = z = 0
    for bit in range(level):
        x |= ((tail >> (3 * bit + 2)) & 1) << bit
        y |= ((tail >> (3 * bit + 1)) & 1) << bit
        z |= ((tail >> (3 * bit + 0)) & 1) << bit
    return x, y, z


def encode_octpath(x: int, y: int, z: int, level: int) -> int:
    """Encode integer cell coordinates as GeoSVR's left-aligned path."""

    x, y, z, level = int(x), int(y), int(z), int(level)
    if level < 1 or level > MAX_NUM_LEVELS:
        raise ValueError(f"level must lie in [1, {MAX_NUM_LEVELS}]")
    limit = 1 << level
    if not (0 <= x < limit and 0 <= y < limit and 0 <= z < limit):
        raise ValueError(f"coordinates must lie in [0, {limit}) at level {level}")
    tail = 0
    for bit in range(level):
        tail |= ((x >> bit) & 1) << (3 * bit + 2)
        tail |= ((y >> bit) & 1) << (3 * bit + 1)
        tail |= ((z >> bit) & 1) << (3 * bit + 0)
    return tail << (3 * (MAX_NUM_LEVELS - level))


def decode_octpaths(octpath: Tensor, octlevel: Tensor) -> Tensor:
    """Vector-compatible wrapper returning integer coordinates ``[N, 3]``."""

    paths, levels = _vectors(octpath, octlevel)
    coordinates = [
        decode_octpath(path, level)
        for path, level in zip(paths.detach().cpu().tolist(), levels.detach().cpu().tolist(), strict=True)
    ]
    if not coordinates:
        return torch.empty((0, 3), dtype=torch.long, device=paths.device)
    return torch.tensor(coordinates, dtype=torch.long, device=paths.device)


def build_parent_index(octpath: Tensor, octlevel: Tensor) -> Tensor:
    """Map each voxel to its directly active parent, using ``-1`` if absent."""

    paths, levels = _vectors(octpath, octlevel)
    keys = [
        (int(level), int(path))
        for path, level in zip(paths.detach().cpu().tolist(), levels.detach().cpu().tolist(), strict=True)
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("(octlevel, octpath) pairs must uniquely identify voxels")
    lookup = {key: index for index, key in enumerate(keys)}
    result = torch.full((len(keys),), -1, dtype=torch.long, device=paths.device)
    for index, (level, path) in enumerate(keys):
        parent = parent_octpath(path, level)
        if parent is not None:
            parent_path, parent_level = parent
            result[index] = lookup.get((parent_level, parent_path), -1)
    return result


def build_nearest_active_ancestor_index(octpath: Tensor, octlevel: Tensor) -> Tensor:
    """Map to the nearest active ancestor at any coarser level."""

    paths, levels = _vectors(octpath, octlevel)
    keys = [
        (int(level), int(path))
        for path, level in zip(paths.detach().cpu().tolist(), levels.detach().cpu().tolist(), strict=True)
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("(octlevel, octpath) pairs must uniquely identify voxels")
    lookup = {key: index for index, key in enumerate(keys)}
    result = torch.full((len(keys),), -1, dtype=torch.long, device=paths.device)
    for index, (level, path) in enumerate(keys):
        while level > 1:
            path = truncate_octpath(path, level, level - 1)
            level -= 1
            if (level, path) in lookup:
                result[index] = lookup[(level, path)]
                break
    return result


@dataclass(frozen=True)
class CoarseMap:
    """Canonical pooled-token assignment independent of voxel input order."""

    index: Tensor
    paths: Tensor
    levels: Tensor
    counts: Tensor

    def __post_init__(self) -> None:
        if self.index.ndim != 1 or self.paths.ndim != 1 or self.levels.ndim != 1 or self.counts.ndim != 1:
            raise ValueError("coarse map tensors must be one-dimensional")
        if self.paths.shape != self.levels.shape or self.paths.shape != self.counts.shape:
            raise ValueError("coarse paths, levels, and counts must have matching shapes")
        if self.index.numel() and (
            int(self.index.min()) < 0 or int(self.index.max()) >= self.paths.shape[0]
        ):
            raise IndexError("coarse indices are out of range")
        if self.counts.numel() and int(self.counts.sum()) != self.index.numel():
            raise ValueError("coarse counts must sum to the number of fine voxels")

    @property
    def num_coarse(self) -> int:
        return int(self.paths.shape[0])


def _coarse_keys(paths: list[int], levels: list[int], coarse_level: int) -> list[tuple[int, int]]:
    keys: list[tuple[int, int]] = []
    for path, level in zip(paths, levels, strict=True):
        ancestor_level = min(level, coarse_level)
        keys.append((ancestor_level, truncate_octpath(path, level, ancestor_level)))
    return keys


def choose_coarse_level(octpath: Tensor, octlevel: Tensor, target_num_tokens: int = 512) -> int:
    """Choose the finest common pooling level with at most the token budget."""

    if target_num_tokens <= 0:
        raise ValueError("target_num_tokens must be positive")
    paths, levels = _vectors(octpath, octlevel)
    if paths.numel() == 0:
        return 0
    path_list = [int(value) for value in paths.detach().cpu().tolist()]
    level_list = [int(value) for value in levels.detach().cpu().tolist()]
    selected = int(levels.min())
    for candidate in range(int(levels.min()), int(levels.max()) + 1):
        count = len(set(_coarse_keys(path_list, level_list, candidate)))
        if count <= target_num_tokens:
            selected = candidate
        else:
            break
    return selected


def build_coarse_map(
    octpath: Tensor,
    octlevel: Tensor,
    coarse_level: int | None = None,
    *,
    target_num_tokens: int = 512,
) -> CoarseMap:
    """Pool every voxel by a fixed-level ancestor using canonical group IDs."""

    paths, levels = _vectors(octpath, octlevel)
    if coarse_level is None:
        coarse_level = choose_coarse_level(paths, levels, target_num_tokens)
    if coarse_level < 1 or coarse_level > MAX_NUM_LEVELS:
        raise ValueError(f"coarse_level must lie in [1, {MAX_NUM_LEVELS}]")
    path_list = [int(value) for value in paths.detach().cpu().tolist()]
    level_list = [int(value) for value in levels.detach().cpu().tolist()]
    keys = _coarse_keys(path_list, level_list, int(coarse_level))
    unique_keys = sorted(set(keys))
    lookup = {key: index for index, key in enumerate(unique_keys)}
    index = torch.tensor([lookup[key] for key in keys], dtype=torch.long, device=paths.device)
    if unique_keys:
        coarse_levels, coarse_paths = zip(*unique_keys, strict=True)
        result_paths = torch.tensor(coarse_paths, dtype=torch.long, device=paths.device)
        result_levels = torch.tensor(coarse_levels, dtype=torch.long, device=paths.device)
        counts = torch.bincount(index, minlength=len(unique_keys))
    else:
        result_paths = torch.empty(0, dtype=torch.long, device=paths.device)
        result_levels = torch.empty(0, dtype=torch.long, device=paths.device)
        counts = torch.empty(0, dtype=torch.long, device=paths.device)
    return CoarseMap(index=index, paths=result_paths, levels=result_levels, counts=counts)


@dataclass(frozen=True)
class VirtualHierarchy:
    """All active and missing ancestor nodes needed for hierarchy messages."""

    paths: Tensor
    levels: Tensor
    parent_index: Tensor
    is_virtual: Tensor
    fine_to_hierarchy: Tensor


def build_virtual_hierarchy(
    octpath: Tensor,
    octlevel: Tensor,
    *,
    minimum_level: int | None = None,
) -> VirtualHierarchy:
    """Create canonical virtual ancestors without changing rendered voxels."""

    paths, levels = _vectors(octpath, octlevel)
    fine_keys = [
        (int(level), int(path))
        for path, level in zip(paths.detach().cpu().tolist(), levels.detach().cpu().tolist(), strict=True)
    ]
    if len(set(fine_keys)) != len(fine_keys):
        raise ValueError("(octlevel, octpath) pairs must uniquely identify voxels")
    if not fine_keys:
        empty_long = torch.empty(0, dtype=torch.long, device=paths.device)
        empty_bool = torch.empty(0, dtype=torch.bool, device=paths.device)
        return VirtualHierarchy(empty_long, empty_long, empty_long, empty_bool, empty_long)
    stop = min(level for level, _ in fine_keys) if minimum_level is None else int(minimum_level)
    if stop < 0:
        raise ValueError("minimum_level cannot be negative")
    all_keys = set(fine_keys)
    for level, path in fine_keys:
        while level > stop:
            path = truncate_octpath(path, level, level - 1)
            level -= 1
            all_keys.add((level, path))
    sorted_keys = sorted(all_keys)
    lookup = {key: index for index, key in enumerate(sorted_keys)}
    hierarchy_levels = torch.tensor([key[0] for key in sorted_keys], dtype=torch.long, device=paths.device)
    hierarchy_paths = torch.tensor([key[1] for key in sorted_keys], dtype=torch.long, device=paths.device)
    parent = torch.full((len(sorted_keys),), -1, dtype=torch.long, device=paths.device)
    for index, (level, path) in enumerate(sorted_keys):
        if level > stop:
            parent_path = truncate_octpath(path, level, level - 1)
            parent[index] = lookup.get((level - 1, parent_path), -1)
        else:
            parent[index] = -1
    fine_set = set(fine_keys)
    is_virtual = torch.tensor(
        [key not in fine_set for key in sorted_keys], dtype=torch.bool, device=paths.device
    )
    fine_to_hierarchy = torch.tensor(
        [lookup[key] for key in fine_keys], dtype=torch.long, device=paths.device
    )
    return VirtualHierarchy(
        paths=hierarchy_paths,
        levels=hierarchy_levels,
        parent_index=parent,
        is_virtual=is_virtual,
        fine_to_hierarchy=fine_to_hierarchy,
    )
