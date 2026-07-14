"""Composition of all required prior-training objectives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from ._utils import as_column, get_value
from .correction_loss import correction_regularization_loss
from .gate_loss import correction_necessity_target, gather_grid_corners, gate_supervision_loss
from .grid_loss import (
    aggregate_corner_predictions,
    grid_prediction_from_voxels,
    shared_grid_density_loss,
    surface_importance_weights,
)
from .invariance_loss import invariance_loss_from_outputs
from .normal_loss import normal_cosine_loss
from .uncertainty_loss import heteroscedastic_uncertainty_loss


@dataclass(frozen=True)
class PriorLossWeights:
    grid: float = 1.0
    normal: float = 0.1
    correction: float = 0.01
    gate: float = 0.1
    uncertainty: float = 0.05
    invariance: float = 0.1

    @classmethod
    def from_mapping(cls, values: Mapping[str, float]) -> "PriorLossWeights":
        aliases = {
            "lambda_grid": "grid",
            "lambda_normal": "normal",
            "lambda_delta": "correction",
            "lambda_gate": "gate",
            "lambda_unc": "uncertainty",
            "lambda_inv": "invariance",
        }
        normalized = {aliases.get(key, key): value for key, value in values.items()}
        return cls(**normalized)


def _mask(batch: Any, name: str) -> Tensor | None:
    masks = get_value(batch, "masks", {}) or {}
    if isinstance(masks, Mapping):
        return masks.get(name)
    return get_value(masks, name)


def _first(batch: Any, names: tuple[str, ...]) -> Tensor | None:
    for name in names:
        value = get_value(batch, name)
        if value is not None:
            return value
    return None


class ComposedPriorLoss(nn.Module):
    """Compute Section 10.9 and return a metric-friendly component dictionary."""

    def __init__(
        self,
        weights: PriorLossWeights | Mapping[str, float] | None = None,
        *,
        density_kind: str = "charbonnier",
        density_epsilon: float = 1e-3,
        surface_tau: float = 0.5,
        gate_tau: float = 0.25,
        invariance_gate_weight: float = 1.0,
        use_surface_weighting: bool = True,
        use_fused_gate_for_grid: bool = True,
    ) -> None:
        super().__init__()
        if weights is None:
            weights = PriorLossWeights()
        elif isinstance(weights, Mapping):
            weights = PriorLossWeights.from_mapping(weights)
        self.weights = weights
        self.density_kind = density_kind
        self.density_epsilon = density_epsilon
        self.surface_tau = surface_tau
        self.gate_tau = gate_tau
        self.invariance_gate_weight = invariance_gate_weight
        self.use_surface_weighting = use_surface_weighting
        self.use_fused_gate_for_grid = use_fused_gate_for_grid

    def _surface_weight(self, batch: Any, target: Tensor) -> Tensor | None:
        explicit = _first(batch, ("grid_surface_weight", "surface_weight"))
        if explicit is not None and explicit.shape[0] == target.shape[0]:
            return as_column(explicit, "grid_surface_weight").to(target)
        signed_distance = _first(batch, ("target_signed_distance", "grid_signed_distance"))
        if signed_distance is not None:
            return surface_importance_weights(
                signed_distance=as_column(signed_distance, "target_signed_distance").to(target),
                tau=self.surface_tau,
            )
        proxies = {
            "opacity": _first(batch, ("grid_opacity", "target_opacity")),
            "max_rendering_weight": _first(batch, ("grid_max_rendering_weight",)),
            "gradient_magnitude": _first(batch, ("grid_gradient_magnitude",)),
            "surface_crossing": _first(batch, ("grid_surface_crossing",)),
        }
        if any(value is not None for value in proxies.values()):
            return surface_importance_weights(
                tau=self.surface_tau,
                **{name: as_column(value, name).to(target) for name, value in proxies.items() if value is not None},
            )
        voxel_surface = _mask(batch, "is_surface_candidate")
        vox_key = get_value(batch, "vox_key")
        if voxel_surface is not None and vox_key is not None:
            voxel_surface = as_column(voxel_surface, "is_surface_candidate").to(target)
            corner_surface = voxel_surface.expand(-1, 8)
            grid_surface, _ = aggregate_corner_predictions(
                corner_surface,
                torch.ones_like(voxel_surface),
                vox_key,
                target.shape[0],
            )
            return grid_surface.clamp(0.0, 1.0)
        # A teacher density logit near its zero-level threshold is the final
        # surface proxy recommended by Section 10.2.
        return surface_importance_weights(
            target_density_logits=target, tau=self.surface_tau
        )

    def forward(
        self,
        output: Any,
        batch: Any,
        *,
        paired_output: Any | None = None,
    ) -> dict[str, Tensor]:
        delta = get_value(output, "voxel_corner_delta")
        learned_gate = get_value(output, "voxel_gate")
        log_variance = get_value(output, "log_variance")
        if delta is None or learned_gate is None or log_variance is None:
            raise AttributeError("output must contain voxel_corner_delta, voxel_gate, and log_variance")
        target_grid = get_value(batch, "target_grid_logits")
        if target_grid is None:
            raise ValueError("target_grid_logits are required to train the prior")
        target_grid = as_column(target_grid, "target_grid_logits").to(delta)
        prediction_grid, _, grid_weight = grid_prediction_from_voxels(
            output, batch, use_fused_gate=self.use_fused_gate_for_grid
        )
        target_grid = target_grid.to(prediction_grid)
        target_grid_mask = get_value(batch, "target_grid_mask")
        if target_grid_mask is None:
            target_grid_mask = _mask(batch, "target_grid")
        valid_grid = grid_weight > 0
        if target_grid_mask is not None:
            valid_grid = valid_grid & as_column(target_grid_mask, "target_grid_mask").to(
                device=valid_grid.device, dtype=torch.bool
            )
        surface_weight = self._surface_weight(batch, target_grid) if self.use_surface_weighting else None
        grid = shared_grid_density_loss(
            prediction_grid,
            target_grid,
            weight=surface_weight,
            mask=valid_grid,
            kind=self.density_kind,  # type: ignore[arg-type]
            epsilon=self.density_epsilon,
        )

        input_grid = as_column(get_value(batch, "input_grid_logits"), "input_grid_logits").to(delta)
        vox_key = get_value(batch, "vox_key")
        input_corner, input_valid = gather_grid_corners(input_grid, vox_key)
        target_corner, target_valid = gather_grid_corners(target_grid, vox_key)
        corner_valid = input_valid & target_valid
        if target_grid_mask is not None:
            target_corner_mask, mask_links_valid = gather_grid_corners(
                as_column(target_grid_mask, "target_grid_mask").to(delta),
                vox_key,
            )
            corner_valid = corner_valid & mask_links_valid & target_corner_mask.bool()
        gate_target = correction_necessity_target(
            input_corner,
            target_corner,
            tau=self.gate_tau,
            corner_mask=corner_valid,
        )
        voxel_valid = corner_valid.any(dim=-1, keepdim=True)
        gate = gate_supervision_loss(learned_gate, gate_target, mask=voxel_valid)

        target_delta = target_corner - input_corner
        corner_error = (delta - target_delta).abs()
        corner_error = torch.where(corner_valid, corner_error, torch.zeros_like(corner_error))
        per_voxel_error = corner_error.sum(dim=-1, keepdim=True) / corner_valid.sum(
            dim=-1, keepdim=True
        ).clamp_min(1)
        uncertainty = heteroscedastic_uncertainty_loss(
            log_variance, per_voxel_error, mask=voxel_valid
        )

        ambiguity = get_value(output, "local_ambiguity")
        if ambiguity is None:
            ambiguity = get_value(batch, "local_ambiguity")
        correction = correction_regularization_loss(delta, ambiguity, mask=voxel_valid)

        zero = delta.sum() * 0.0
        predicted_normal = get_value(output, "auxiliary_normal")
        target_normal = _first(batch, ("target_normals", "target_normal"))
        if predicted_normal is not None and target_normal is not None:
            normal_mask = _mask(batch, "has_normal")
            target_normal_mask = get_value(batch, "target_normal_mask")
            normal_mask = (
                as_column(normal_mask, "has_normal").bool()
                if normal_mask is not None
                else torch.ones_like(voxel_valid)
            )
            normal_mask = normal_mask.to(voxel_valid.device)
            if target_normal_mask is not None:
                normal_mask = normal_mask & as_column(
                    target_normal_mask, "target_normal_mask"
                ).to(device=voxel_valid.device, dtype=torch.bool)
            normal_mask = normal_mask & voxel_valid
            normal = normal_cosine_loss(
                predicted_normal, target_normal.to(predicted_normal), mask=normal_mask
            )
        else:
            normal = zero

        if paired_output is not None:
            invariance_mask = _mask(batch, "invariance")
            if invariance_mask is None:
                invariance_mask = voxel_valid
            invariance = invariance_loss_from_outputs(
                output,
                paired_output,
                gate_weight=self.invariance_gate_weight,
                mask=invariance_mask,
            )
        else:
            invariance = zero

        total = (
            self.weights.grid * grid
            + self.weights.normal * normal
            + self.weights.correction * correction
            + self.weights.gate * gate
            + self.weights.uncertainty * uncertainty
            + self.weights.invariance * invariance
        )
        return {
            "total": total,
            "grid": grid,
            "normal": normal,
            "correction": correction,
            "gate": gate,
            "uncertainty": uncertainty,
            "invariance": invariance,
            "gate_target_mean": gate_target[voxel_valid].mean() if voxel_valid.any() else zero,
            "surface_weight_mean": surface_weight.mean() if surface_weight is not None else zero + 1.0,
        }

    def total_loss(self, output: Any, batch: Any, *, paired_output: Any | None = None) -> Tensor:
        return self(output, batch, paired_output=paired_output)["total"]


PriorLoss = ComposedPriorLoss
