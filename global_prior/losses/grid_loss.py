"""Shared-grid density and target-surface-weighted objectives."""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import Tensor, nn

from ._utils import as_column, get_value, masked_mean, output_gate


def aggregate_corner_predictions(
    voxel_corner_delta: Tensor,
    voxel_weight: Tensor,
    vox_key: Tensor,
    num_grid_points: int,
    *,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Differentiably reconcile voxel-corner predictions at shared grid points.

    This mirrors the public graph aggregation contract, and accepts ``-1`` as a
    padded/invalid key. Invalid corners contribute neither numerator nor weight.
    """

    if num_grid_points < 0:
        raise ValueError("num_grid_points cannot be negative")
    if voxel_corner_delta.ndim == 3 and voxel_corner_delta.shape[-1] == 1:
        voxel_corner_delta = voxel_corner_delta[..., 0]
    if voxel_corner_delta.ndim != 2 or voxel_corner_delta.shape[1] != 8:
        raise ValueError(
            f"voxel_corner_delta must have shape [N, 8], got {tuple(voxel_corner_delta.shape)}"
        )
    if vox_key.shape != voxel_corner_delta.shape:
        raise ValueError(f"vox_key must have shape {tuple(voxel_corner_delta.shape)}")
    if voxel_weight.ndim == 1:
        voxel_weight = voxel_weight[:, None]
    if voxel_weight.ndim != 2 or voxel_weight.shape[0] != voxel_corner_delta.shape[0]:
        raise ValueError("voxel_weight must have shape [N], [N, 1], or [N, 8]")
    if voxel_weight.shape[1] == 1:
        voxel_weight = voxel_weight.expand_as(voxel_corner_delta)
    elif voxel_weight.shape[1] != 8:
        raise ValueError("voxel_weight must have shape [N], [N, 1], or [N, 8]")

    flat_key = vox_key.reshape(-1).long()
    flat_delta = voxel_corner_delta.reshape(-1)
    flat_weight = voxel_weight.to(voxel_corner_delta).reshape(-1).clamp_min(0.0)
    valid = (flat_key >= 0) & (flat_key < num_grid_points)
    grid_sum = voxel_corner_delta.new_zeros(num_grid_points)
    grid_weight = voxel_corner_delta.new_zeros(num_grid_points)
    if valid.any():
        grid_sum.index_add_(0, flat_key[valid], flat_delta[valid] * flat_weight[valid])
        grid_weight.index_add_(0, flat_key[valid], flat_weight[valid])
    grid_delta = torch.where(
        grid_weight > eps, grid_sum / grid_weight.clamp_min(eps), torch.zeros_like(grid_sum)
    )
    return grid_delta.unsqueeze(-1), grid_weight.unsqueeze(-1)


def grid_prediction_from_voxels(
    output: Any,
    batch: Any,
    *,
    use_fused_gate: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply effective corner residuals and aggregate them to unique grid keys."""

    delta = get_value(output, "voxel_corner_delta")
    if delta is None:
        raise AttributeError("prior output is missing voxel_corner_delta")
    input_logits = get_value(batch, "input_grid_logits")
    vox_key = get_value(batch, "vox_key")
    if input_logits is None or vox_key is None:
        raise AttributeError("batch must contain input_grid_logits and vox_key")
    input_logits = as_column(input_logits, "input_grid_logits")
    gate = as_column(output_gate(output, fused=use_fused_gate), "voxel_gate").to(delta)
    effective_delta = delta * gate
    aggregation_weight = get_value(batch, "corner_aggregation_weight")
    if aggregation_weight is None:
        aggregation_weight = get_value(batch, "voxel_aggregation_weight")
    if aggregation_weight is None:
        aggregation_weight = torch.ones_like(gate)
    grid_delta, grid_weight = aggregate_corner_predictions(
        effective_delta, aggregation_weight, vox_key, input_logits.shape[0]
    )
    return input_logits + grid_delta.to(input_logits), grid_delta, grid_weight


def robust_density_error(
    prediction: Tensor,
    target: Tensor,
    *,
    kind: Literal["l1", "charbonnier", "smooth_l1"] = "l1",
    epsilon: float = 1e-3,
) -> Tensor:
    difference = prediction - target
    if kind == "l1":
        return difference.abs()
    if kind == "charbonnier":
        return (difference.square() + epsilon**2).sqrt() - epsilon
    if kind == "smooth_l1":
        return torch.nn.functional.smooth_l1_loss(prediction, target, reduction="none")
    raise ValueError(f"unknown robust density error {kind!r}")


def shared_grid_density_loss(
    prediction: Tensor,
    target: Tensor,
    *,
    weight: Tensor | None = None,
    mask: Tensor | None = None,
    kind: Literal["l1", "charbonnier", "smooth_l1"] = "l1",
    epsilon: float = 1e-3,
) -> Tensor:
    prediction = as_column(prediction, "prediction")
    target = as_column(target, "target").to(prediction)
    if prediction.shape != target.shape:
        raise ValueError(f"prediction and target shapes differ: {prediction.shape} vs {target.shape}")
    return masked_mean(
        robust_density_error(prediction, target, kind=kind, epsilon=epsilon),
        weight=weight,
        mask=mask,
    )


def surface_importance_weights(
    *,
    signed_distance: Tensor | None = None,
    target_density_logits: Tensor | None = None,
    opacity: Tensor | None = None,
    max_rendering_weight: Tensor | None = None,
    gradient_magnitude: Tensor | None = None,
    surface_crossing: Tensor | None = None,
    tau: float = 0.05,
) -> Tensor:
    """Build Section 10.2 weights from the strongest available supervision."""

    if tau <= 0:
        raise ValueError("tau must be positive")
    if signed_distance is not None:
        return (-signed_distance.abs() / tau).exp()
    candidates = []
    if target_density_logits is not None:
        # The renderer's density threshold corresponds to logit zero.
        candidates.append((-target_density_logits.abs() / tau).exp())
    for value in (opacity, max_rendering_weight, gradient_magnitude, surface_crossing):
        if value is not None:
            value = value.float() if not torch.is_floating_point(value) else value
            scale = value.detach().abs().amax().clamp_min(torch.finfo(value.dtype).eps)
            candidates.append((value / scale).clamp(0.0, 1.0))
    if not candidates:
        raise ValueError("at least one target-surface signal is required")
    result = candidates[0]
    for candidate in candidates[1:]:
        result = torch.maximum(result, candidate.to(result))
    return result


class SharedGridDensityLoss(nn.Module):
    def __init__(self, kind: str = "l1", epsilon: float = 1e-3) -> None:
        super().__init__()
        self.kind = kind
        self.epsilon = epsilon

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        weight: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        return shared_grid_density_loss(
            prediction,
            target,
            weight=weight,
            mask=mask,
            kind=self.kind,  # type: ignore[arg-type]
            epsilon=self.epsilon,
        )


class SurfaceWeightedGridLoss(SharedGridDensityLoss):
    def __init__(self, kind: str = "l1", epsilon: float = 1e-3, tau: float = 0.05) -> None:
        super().__init__(kind, epsilon)
        self.tau = tau

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        *,
        signed_distance: Tensor | None = None,
        surface_weight: Tensor | None = None,
        mask: Tensor | None = None,
        **surface_proxies: Tensor,
    ) -> Tensor:
        weight = surface_weight
        if weight is None:
            weight = surface_importance_weights(
                signed_distance=signed_distance,
                target_density_logits=target if signed_distance is None and not surface_proxies else None,
                tau=self.tau,
                **surface_proxies,
            )
        return super().forward(prediction, target, weight=weight, mask=mask)


GridDensityLoss = SharedGridDensityLoss
