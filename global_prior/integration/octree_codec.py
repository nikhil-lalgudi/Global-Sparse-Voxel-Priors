"""CPU-safe codec for GeoSVR's left-aligned 16-level octree paths.

The upstream CUDA extension is intentionally not imported here.  Offline
export, teacher alignment, and unit tests therefore work on machines without a
CUDA toolchain.
"""

from __future__ import annotations

import torch


MAX_NUM_LEVELS = 16

# GeoSVR corner ordering, matching build_grid_pts_link:
# [000, 001, 010, 011, 100, 101, 110, 111].
CORNER_OFFSETS = torch.tensor(
    [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1],
    ],
    dtype=torch.int64,
)


def _canonical_paths_levels(
    octpath: torch.Tensor, octlevel: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    path = octpath.reshape(-1).to(dtype=torch.int64)
    level = octlevel.reshape(-1).to(device=path.device, dtype=torch.int64)
    if path.shape != level.shape:
        raise ValueError("octpath and octlevel must contain the same number of entries")
    if level.numel() and ((level < 1).any() or (level > MAX_NUM_LEVELS).any()):
        raise ValueError(f"GeoSVR octree levels must lie in [1, {MAX_NUM_LEVELS}]")
    return path, level


def decode_octpath(
    octpath: torch.Tensor,
    octlevel: torch.Tensor,
    *,
    max_levels: int = MAX_NUM_LEVELS,
) -> torch.Tensor:
    """Decode left-aligned GeoSVR paths to integer XYZ cell coordinates."""

    if max_levels != MAX_NUM_LEVELS:
        raise ValueError("GeoSVR checkpoints use exactly 16 path levels")
    path, level = _canonical_paths_levels(octpath, octlevel)
    shift = 3 * (max_levels - level)
    tail = torch.bitwise_right_shift(path, shift)
    xyz = torch.zeros(path.numel(), 3, dtype=torch.int64, device=path.device)
    for bit in range(max_levels):
        active = bit < level
        if not bool(active.any()):
            break
        xyz[:, 0] |= (((tail >> (3 * bit + 2)) & 1) << bit) * active
        xyz[:, 1] |= (((tail >> (3 * bit + 1)) & 1) << bit) * active
        xyz[:, 2] |= (((tail >> (3 * bit + 0)) & 1) << bit) * active
    return xyz


def encode_octpath(
    coordinates: torch.Tensor,
    levels: torch.Tensor,
    *,
    max_levels: int = MAX_NUM_LEVELS,
) -> torch.Tensor:
    """Encode integer cell coordinates to GeoSVR's left-aligned path format."""

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("coordinates must have shape [N, 3]")
    level = levels.reshape(-1).to(device=coordinates.device, dtype=torch.int64)
    coordinates = coordinates.to(dtype=torch.int64)
    if level.numel() != coordinates.shape[0]:
        raise ValueError("levels must have one entry per coordinate")
    if level.numel() and ((level < 1).any() or (level > max_levels).any()):
        raise ValueError(f"levels must lie in [1, {max_levels}]")
    max_coordinate = (torch.ones_like(level) << level) - 1
    if coordinates.numel() and (
        (coordinates < 0).any() or (coordinates > max_coordinate[:, None]).any()
    ):
        raise ValueError("coordinates are outside their level's integer grid")
    tail = torch.zeros(coordinates.shape[0], dtype=torch.int64, device=coordinates.device)
    for bit in range(max_levels):
        active = bit < level
        tail |= (((coordinates[:, 0] >> bit) & 1) << (3 * bit + 2)) * active
        tail |= (((coordinates[:, 1] >> bit) & 1) << (3 * bit + 1)) * active
        tail |= (((coordinates[:, 2] >> bit) & 1) << (3 * bit + 0)) * active
    return torch.bitwise_left_shift(tail, 3 * (max_levels - level)).unsqueeze(-1)


def parent_paths(octpath: torch.Tensor, octlevel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return truncated parent identities; level-1 voxels receive path/level 0."""

    path, level = _canonical_paths_levels(octpath, octlevel)
    parent_level = (level - 1).clamp_min(0)
    shift = 3 * (MAX_NUM_LEVELS - parent_level)
    parent = torch.where(
        parent_level > 0,
        torch.bitwise_left_shift(torch.bitwise_right_shift(path, shift), shift),
        torch.zeros_like(path),
    )
    return parent.unsqueeze(-1), parent_level.unsqueeze(-1)


def ancestor_paths(
    octpath: torch.Tensor,
    octlevel: torch.Tensor,
    level_offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if level_offset < 0:
        raise ValueError("level_offset must be non-negative")
    path, level = _canonical_paths_levels(octpath, octlevel)
    ancestor_level = (level - level_offset).clamp_min(1)
    shift = 3 * (MAX_NUM_LEVELS - ancestor_level)
    ancestor = torch.bitwise_left_shift(torch.bitwise_right_shift(path, shift), shift)
    return ancestor.unsqueeze(-1), ancestor_level.unsqueeze(-1)


def finest_grid_corner_keys(
    octpath: torch.Tensor,
    octlevel: torch.Tensor,
) -> torch.Tensor:
    """Return per-voxel corner XYZ keys on GeoSVR's finest integer grid."""

    _, level = _canonical_paths_levels(octpath, octlevel)
    coordinates = decode_octpath(octpath, level)
    scale = (torch.ones_like(level) << (MAX_NUM_LEVELS - level)).reshape(-1, 1, 1)
    base = coordinates[:, None, :] * scale
    offsets = CORNER_OFFSETS.to(base.device)[None, :, :] * scale
    return base + offsets


def build_grid_point_links(
    octpath: torch.Tensor,
    octlevel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce GeoSVR's sorted unique grid keys and voxel-to-grid links."""

    corners = finest_grid_corner_keys(octpath, octlevel)
    grid_keys, inverse = torch.unique(corners.reshape(-1, 3), dim=0, sorted=True, return_inverse=True)
    return grid_keys, inverse.reshape(-1, 8)


def normalized_centers_and_sizes(
    octpath: torch.Tensor,
    octlevel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return centers in [-0.5, 0.5]^3 and edge lengths relative to scene extent."""

    _, level = _canonical_paths_levels(octpath, octlevel)
    coordinates = decode_octpath(octpath, level).to(torch.float32)
    cells = torch.pow(torch.tensor(2.0, device=coordinates.device), level.float())[:, None]
    centers = (coordinates + 0.5) / cells - 0.5
    sizes = 1.0 / cells
    return centers, sizes
