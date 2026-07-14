"""Confidence-gated aggregation and bounded updates to shared grid points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .optimizer_state import damp_adam_state


@dataclass(frozen=True)
class CorrectionStats:
    gate_mean: float
    gate_p90: float
    delta_abs_mean: float
    delta_abs_max: float
    changed_grid_fraction: float
    predicted_uncertainty: float | None = None
    time_ms: float | None = None
    memory_mb: float | None = None

    def as_log_dict(self) -> dict[str, float]:
        result = {
            "global_prior/gate_mean": self.gate_mean,
            "global_prior/gate_p90": self.gate_p90,
            "global_prior/delta_abs_mean": self.delta_abs_mean,
            "global_prior/delta_abs_max": self.delta_abs_max,
            "global_prior/changed_grid_fraction": self.changed_grid_fraction,
        }
        if self.predicted_uncertainty is not None:
            result["global_prior/predicted_uncertainty"] = self.predicted_uncertainty
        if self.time_ms is not None:
            result["global_prior/time_ms"] = self.time_ms
        if self.memory_mb is not None:
            result["global_prior/memory_mb"] = self.memory_mb
        return result


def local_ambiguity(
    photo_residual: torch.Tensor,
    depth_residual: torch.Tensor,
    multiview_residual: torch.Tensor,
    level_uncertainty: torch.Tensor,
    visibility: torch.Tensor,
    coefficients: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 0.5, 1.0),
) -> torch.Tensor:
    values = [photo_residual, depth_residual, multiview_residual, level_uncertainty]
    score = sum(coef * value for coef, value in zip(coefficients[:4], values))
    score = score - coefficients[4] * visibility
    return torch.sigmoid(score)


def confidence_fusion(
    learned_gate: torch.Tensor,
    ambiguity: torch.Tensor,
    log_variance: torch.Tensor,
) -> torch.Tensor:
    r"""Fuse learned necessity, local ambiguity, and predicted confidence.

    ``log_variance`` represents :math:`\log \sigma^2`; consequently the plan's
    confidence term :math:`\exp(-\sigma^2)` is evaluated as
    ``exp(-exp(log_variance))``.
    """

    variance = torch.exp(log_variance.clamp(min=-12.0, max=12.0))
    predicted_confidence = torch.exp(-variance)
    return learned_gate.clamp(0.0, 1.0) * ambiguity.clamp(0.0, 1.0) * predicted_confidence


def _scatter_mean(
    values: torch.Tensor,
    indices: torch.Tensor,
    count: int,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = values.reshape(-1, 1)
    indices = indices.reshape(-1).long()
    if values.shape[0] != indices.numel():
        raise ValueError("values and indices must have the same flattened length")
    if weights is None:
        weights = torch.ones_like(values)
    else:
        weights = torch.broadcast_to(weights, values.shape).to(values)
    numerator = torch.zeros(count, 1, device=values.device, dtype=values.dtype)
    denominator = torch.zeros_like(numerator)
    numerator.index_add_(0, indices, values * weights)
    denominator.index_add_(0, indices, weights)
    return numerator / denominator.clamp_min(torch.finfo(values.dtype).eps), denominator


def prepare_grid_correction(
    voxel_corner_delta: torch.Tensor,
    voxel_gate: torch.Tensor,
    vox_key: torch.Tensor,
    num_grid_points: int,
    voxel_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregate effective voxel-corner corrections onto shared grid points.

    Section 7 defines the effective proposal as ``gate * raw_delta`` *before*
    Section 3's shared-grid aggregation.  Doing the multiplication after
    separately averaging deltas and gates would introduce cross terms and make
    training differ from reconstruction-time integration.
    """

    if voxel_corner_delta.ndim != 2 or voxel_corner_delta.shape[1] != 8:
        raise ValueError("voxel_corner_delta must have shape [N, 8]")
    if vox_key.shape != voxel_corner_delta.shape:
        raise ValueError("vox_key must have the same [N, 8] shape as corner deltas")
    if voxel_gate.ndim == 1:
        voxel_gate = voxel_gate[:, None]
    if voxel_gate.shape != (voxel_corner_delta.shape[0], 1):
        raise ValueError("voxel_gate must have shape [N, 1]")
    if vox_key.numel() and (vox_key.min() < 0 or vox_key.max() >= num_grid_points):
        raise IndexError("vox_key contains an out-of-range shared-grid index")
    corner_weight = None
    if voxel_weight is not None:
        corner_weight = torch.broadcast_to(voxel_weight, voxel_corner_delta.shape).reshape(-1, 1)
    corner_gate = voxel_gate.expand(-1, 8)
    grid_delta, coverage = _scatter_mean(
        voxel_corner_delta * corner_gate, vox_key, num_grid_points, corner_weight
    )
    grid_gate, _ = _scatter_mean(corner_gate, vox_key, num_grid_points, corner_weight)
    grid_gate = grid_gate.clamp(0.0, 1.0)
    return grid_delta, grid_gate, coverage


def _geometry_parameter(model: Any) -> torch.Tensor:
    parameter = getattr(model, "_geo_grid_pts", None)
    if parameter is None:
        parameter = getattr(model, "geo_grid_logits", None)
    if not torch.is_tensor(parameter) or not parameter.is_floating_point():
        raise TypeError("Model must expose _geo_grid_pts as a floating-point tensor")
    return parameter


@torch.no_grad()
def apply_global_correction(
    model: Any,
    grid_delta: torch.Tensor,
    grid_gate: torch.Tensor,
    *,
    step_size: float,
    max_delta: float,
    optimizer: torch.optim.Optimizer | None = None,
    momentum_keep: float = 0.0,
    grid_delta_is_gated: bool = True,
    changed_epsilon: float = 1.0e-8,
    predicted_uncertainty: torch.Tensor | None = None,
) -> CorrectionStats:
    """Apply a clamped, confidence-gated correction in-place."""

    if not 0.0 < step_size <= 1.0:
        raise ValueError("step_size must lie in (0, 1]")
    if max_delta <= 0:
        raise ValueError("max_delta must be positive")
    parameter = _geometry_parameter(model)
    delta = grid_delta.to(device=parameter.device, dtype=parameter.dtype)
    gate = grid_gate.to(device=parameter.device, dtype=parameter.dtype).clamp(0.0, 1.0)
    if delta.shape != parameter.shape or gate.shape != parameter.shape:
        raise ValueError(
            f"Correction shapes {delta.shape}/{gate.shape} do not match geometry {parameter.shape}"
        )
    gated_delta = delta if grid_delta_is_gated else gate * delta
    effective = (step_size * gated_delta).clamp(min=-max_delta, max=max_delta)
    changed = effective.abs().reshape(parameter.shape[0], -1).amax(dim=1) > changed_epsilon
    parameter.add_(effective)
    damp_adam_state(optimizer, parameter, changed, momentum_keep)

    flat_gate = gate.reshape(-1)
    flat_delta = effective.abs().reshape(-1)
    return CorrectionStats(
        gate_mean=float(flat_gate.mean().cpu()) if flat_gate.numel() else 0.0,
        gate_p90=float(torch.quantile(flat_gate.float(), 0.9).cpu()) if flat_gate.numel() else 0.0,
        delta_abs_mean=float(flat_delta.mean().cpu()) if flat_delta.numel() else 0.0,
        delta_abs_max=float(flat_delta.max().cpu()) if flat_delta.numel() else 0.0,
        changed_grid_fraction=float(changed.float().mean().cpu()) if changed.numel() else 0.0,
        predicted_uncertainty=(
            float(torch.exp(predicted_uncertainty.clamp(-12, 12)).mean().cpu())
            if predicted_uncertainty is not None
            else None
        ),
    )


def frozen_prior_regularization(
    current_grid_logits: torch.Tensor,
    grid_delta: torch.Tensor,
    grid_gate: torch.Tensor,
    reduction: str = "mean",
    *,
    grid_delta_is_gated: bool = True,
) -> torch.Tensor:
    effective_delta = grid_delta if grid_delta_is_gated else grid_gate * grid_delta
    target = (current_grid_logits + effective_delta).detach()
    loss = (current_grid_logits - target).abs()
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Unsupported reduction: {reduction}")


def gate_detection_target(
    input_corner_logits: torch.Tensor,
    target_corner_logits: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    if tau <= 0:
        raise ValueError("tau must be positive")
    error = (input_corner_logits - target_corner_logits).abs().mean(dim=-1, keepdim=True)
    return (error / tau).clamp(0.0, 1.0)


def gate_binary_cross_entropy(predicted_gate: torch.Tensor, target_gate: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy(predicted_gate.clamp(1e-6, 1 - 1e-6), target_gate)
