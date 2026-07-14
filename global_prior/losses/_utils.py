"""Reduction and duck-typing helpers for prior objectives."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor


def get_value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def as_column(value: Tensor, name: str) -> Tensor:
    if value.ndim == 1:
        return value.unsqueeze(-1)
    if value.ndim == 2 and value.shape[1] == 1:
        return value
    raise ValueError(f"{name} must have shape [N] or [N, 1], got {tuple(value.shape)}")


def finite_mask(*values: Tensor) -> Tensor:
    mask = torch.ones_like(values[0], dtype=torch.bool)
    for value in values:
        mask = mask & torch.isfinite(value)
    return mask


def masked_mean(value: Tensor, weight: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
    if mask is None:
        mask = torch.ones_like(value, dtype=torch.bool)
    else:
        if mask.ndim == 1 and value.ndim > 1 and mask.shape[0] == value.shape[0]:
            mask = mask.reshape((-1,) + (1,) * (value.ndim - 1))
        mask = torch.broadcast_to(mask.bool(), value.shape)
    mask = mask & torch.isfinite(value)
    if weight is None:
        weight = torch.ones_like(value)
    else:
        if weight.ndim == 1 and value.ndim > 1 and weight.shape[0] == value.shape[0]:
            weight = weight.reshape((-1,) + (1,) * (value.ndim - 1))
        weight = torch.broadcast_to(weight.to(value), value.shape)
        mask = mask & torch.isfinite(weight)
    effective_weight = torch.where(mask, weight.clamp_min(0.0), torch.zeros_like(weight))
    numerator = (torch.where(mask, value, torch.zeros_like(value)) * effective_weight).sum()
    denominator = effective_weight.sum()
    # Keeping a graph-connected zero makes optional empty objectives safe in a
    # composed loss and produces exactly zero gradient.
    return numerator / denominator.clamp_min(torch.finfo(value.dtype).eps)


def output_gate(output: Any, fused: bool = True) -> Tensor:
    if fused:
        gate = get_value(output, "fused_gate")
        if gate is not None:
            return gate
    gate = get_value(output, "voxel_gate")
    if gate is None:
        raise AttributeError("prior output is missing voxel_gate")
    return gate
