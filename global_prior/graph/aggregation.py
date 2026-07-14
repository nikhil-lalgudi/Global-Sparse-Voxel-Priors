"""Differentiable aggregation from voxel-corner proposals to shared grid points."""

from __future__ import annotations

import torch
from torch import Tensor


def _validate_keys(vox_key: Tensor, shape: tuple[int, int], num_grid_points: int) -> Tensor:
    if not isinstance(vox_key, Tensor):
        raise TypeError("vox_key must be a torch.Tensor")
    if vox_key.shape != shape:
        raise ValueError(f"vox_key must have shape {shape}, got {tuple(vox_key.shape)}")
    if vox_key.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError("vox_key must use an integer dtype")
    if num_grid_points < 0:
        raise ValueError("num_grid_points cannot be negative")
    keys = vox_key.to(dtype=torch.long)
    valid = keys >= 0
    if bool((keys[valid] >= num_grid_points).any()):
        raise IndexError(f"vox_key contains an index outside [0, {num_grid_points})")
    return keys


def aggregate_corner_predictions(
    voxel_corner_delta: Tensor,
    voxel_weight: Tensor,
    vox_key: Tensor,
    num_grid_points: int,
    *,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Aggregate weighted corner proposals onto unique geometry grid points.

    Args:
        voxel_corner_delta: Per-voxel proposals with shape ``[N, 8]``.
        voxel_weight: Non-negative confidence with shape ``[N]``, ``[N, 1]``,
            or ``[N, 8]``.
        vox_key: Shared grid-point indices with shape ``[N, 8]``.  ``-1`` may
            be used for padded corners and is ignored.
        num_grid_points: Number ``K`` of unique grid points.

    Returns:
        ``grid_delta`` and accumulated ``grid_weight``, each with shape ``[K, 1]``.
        Grid points receiving no proposal have a zero delta and zero weight.
    """

    if not isinstance(voxel_corner_delta, Tensor) or not voxel_corner_delta.is_floating_point():
        raise TypeError("voxel_corner_delta must be a floating-point tensor")
    if voxel_corner_delta.ndim != 2 or voxel_corner_delta.shape[1] != 8:
        raise ValueError("voxel_corner_delta must have shape [N, 8]")
    n = voxel_corner_delta.shape[0]
    if not isinstance(voxel_weight, Tensor) or not voxel_weight.is_floating_point():
        raise TypeError("voxel_weight must be a floating-point tensor")
    if voxel_weight.ndim == 1 and voxel_weight.shape == (n,):
        weights = voxel_weight[:, None].expand(-1, 8)
    elif voxel_weight.shape == (n, 1):
        weights = voxel_weight.expand(-1, 8)
    elif voxel_weight.shape == (n, 8):
        weights = voxel_weight
    else:
        raise ValueError("voxel_weight must have shape [N], [N, 1], or [N, 8]")
    if weights.device != voxel_corner_delta.device or vox_key.device != voxel_corner_delta.device:
        raise ValueError("delta, weight, and vox_key must be on the same device")
    if not bool(torch.isfinite(voxel_corner_delta).all()):
        raise ValueError("voxel_corner_delta contains NaN or infinity")
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("voxel_weight must be finite and non-negative")
    if eps <= 0:
        raise ValueError("eps must be positive")
    keys = _validate_keys(vox_key, (n, 8), int(num_grid_points))
    valid = keys >= 0
    flat_keys = keys[valid]
    flat_weights = weights.to(dtype=voxel_corner_delta.dtype)[valid]
    flat_weighted_delta = voxel_corner_delta[valid] * flat_weights
    numerator = torch.zeros(
        int(num_grid_points),
        dtype=voxel_corner_delta.dtype,
        device=voxel_corner_delta.device,
    )
    denominator = torch.zeros_like(numerator)
    if flat_keys.numel():
        numerator.index_add_(0, flat_keys, flat_weighted_delta)
        denominator.index_add_(0, flat_keys, flat_weights)
    average = torch.where(
        denominator > 0,
        numerator / (denominator + eps),
        torch.zeros_like(numerator),
    )
    return average[:, None], denominator[:, None]


def gather_grid_corners(grid_values: Tensor, vox_key: Tensor) -> Tensor:
    """Gather a ``[K]`` or ``[K, D]`` grid tensor into ``[N, 8, D]`` corners."""

    if not isinstance(grid_values, Tensor) or grid_values.ndim not in (1, 2):
        raise ValueError("grid_values must have shape [K] or [K, D]")
    if vox_key.ndim != 2 or vox_key.shape[1] != 8:
        raise ValueError("vox_key must have shape [N, 8]")
    if grid_values.device != vox_key.device:
        raise ValueError("grid_values and vox_key must be on the same device")
    keys = _validate_keys(vox_key, tuple(vox_key.shape), grid_values.shape[0])
    if bool((keys < 0).any()):
        raise ValueError("gather_grid_corners does not accept padded negative keys")
    return grid_values[keys]


def aggregate_corner_values(
    voxel_corner_values: Tensor,
    vox_key: Tensor,
    num_grid_points: int,
    *,
    reduce: str = "mean",
) -> Tensor:
    """General unweighted sum/mean aggregation for ``[N, 8, D]`` values."""

    squeeze = voxel_corner_values.ndim == 2
    values = voxel_corner_values.unsqueeze(-1) if squeeze else voxel_corner_values
    if values.ndim != 3 or values.shape[1] != 8:
        raise ValueError("voxel_corner_values must have shape [N, 8] or [N, 8, D]")
    if reduce not in {"sum", "mean"}:
        raise ValueError("reduce must be 'sum' or 'mean'")
    n, _, width = values.shape
    keys = _validate_keys(vox_key, (n, 8), int(num_grid_points))
    valid = keys >= 0
    result = torch.zeros(
        (num_grid_points, width), dtype=values.dtype, device=values.device
    )
    counts = torch.zeros(num_grid_points, dtype=values.dtype, device=values.device)
    if bool(valid.any()):
        result.index_add_(0, keys[valid], values[valid])
        counts.index_add_(0, keys[valid], torch.ones_like(keys[valid], dtype=values.dtype))
    if reduce == "mean":
        result = result / counts.clamp_min(1).unsqueeze(-1)
    return result[:, 0] if squeeze else result
