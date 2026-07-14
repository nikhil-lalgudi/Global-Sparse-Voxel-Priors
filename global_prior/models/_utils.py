"""Small tensor helpers shared by the prior models.

The data pipeline intentionally exposes a dataclass-like object, but keeping the
model duck typed makes it easy to run synthetic experiments and load older
cached samples represented as dictionaries.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor


_MISSING = object()


def get_field(obj: Any, name: str, default: Any = _MISSING) -> Any:
    """Read ``name`` from either a mapping or an attribute-bearing object."""

    if isinstance(obj, Mapping) and name in obj:
        return obj[name]
    if hasattr(obj, name):
        return getattr(obj, name)
    if default is _MISSING:
        raise AttributeError(f"batch is missing required field {name!r}")
    return default


def get_first_field(obj: Any, names: tuple[str, ...], default: Any = _MISSING) -> Any:
    for name in names:
        try:
            value = get_field(obj, name)
        except AttributeError:
            continue
        if value is not None:
            return value
    if default is _MISSING:
        joined = ", ".join(repr(name) for name in names)
        raise AttributeError(f"batch is missing all of the fields: {joined}")
    return default


def as_column(value: Tensor, *, name: str = "tensor") -> Tensor:
    if value.ndim == 1:
        return value.unsqueeze(-1)
    if value.ndim == 2 and value.shape[-1] == 1:
        return value
    raise ValueError(f"{name} must have shape [N] or [N, 1], got {tuple(value.shape)}")


def as_vector(value: Tensor, *, name: str = "tensor") -> Tensor:
    if value.ndim == 1:
        return value
    if value.ndim == 2 and value.shape[-1] == 1:
        return value[:, 0]
    raise ValueError(f"{name} must have shape [N] or [N, 1], got {tuple(value.shape)}")


def canonical_edge_index(edge_index: Tensor) -> Tensor:
    """Return an integer ``[2, E]`` edge index."""

    if edge_index.ndim != 2:
        raise ValueError(f"edge_index must be rank two, got {tuple(edge_index.shape)}")
    if edge_index.shape[0] == 2:
        result = edge_index
    elif edge_index.shape[1] == 2:
        result = edge_index.t()
    else:
        raise ValueError(f"edge_index must have shape [2, E] or [E, 2], got {tuple(edge_index.shape)}")
    return result.long()


def segment_sum(values: Tensor, index: Tensor, num_segments: int) -> Tensor:
    if values.shape[0] != index.numel():
        raise ValueError("values and index must have the same leading dimension")
    out = values.new_zeros((num_segments,) + values.shape[1:])
    if index.numel():
        out.index_add_(0, index.long(), values)
    return out


def segment_mean(values: Tensor, index: Tensor, num_segments: int) -> Tensor:
    summed = segment_sum(values, index, num_segments)
    counts = values.new_zeros(num_segments)
    if index.numel():
        counts.index_add_(0, index.long(), values.new_ones(index.numel()))
    denominator = counts.clamp_min(1).reshape((-1,) + (1,) * (values.ndim - 1))
    return summed / denominator


def segment_max(values: Tensor, index: Tensor, num_segments: int) -> Tensor:
    if values.shape[0] != index.numel():
        raise ValueError("values and index must have the same leading dimension")
    if num_segments == 0:
        return values.new_empty((0,) + values.shape[1:])
    out = values.new_full((num_segments,) + values.shape[1:], -torch.inf)
    if index.numel():
        expanded = index.long().reshape((-1,) + (1,) * (values.ndim - 1)).expand_as(values)
        out.scatter_reduce_(0, expanded, values, reduce="amax", include_self=True)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


def get_mask(batch: Any, name: str, reference: Tensor, default: float = 0.0) -> Tensor:
    masks = get_field(batch, "masks", {}) or {}
    value = masks.get(name) if isinstance(masks, Mapping) else get_field(masks, name, None)
    if value is None:
        return reference.new_full((reference.shape[0], 1), default)
    value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    return as_column(value, name=f"masks[{name!r}]")


def safe_normalize(value: Tensor, eps: float = 1e-6) -> Tensor:
    return value / value.norm(dim=-1, keepdim=True).clamp_min(eps)
