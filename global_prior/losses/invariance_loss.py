"""Appearance-corruption invariance objective for geometry predictions."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from ._utils import as_column, get_value, masked_mean


def appearance_invariance_loss(
    delta_a: Tensor,
    delta_b: Tensor,
    gate_a: Tensor,
    gate_b: Tensor,
    *,
    gate_weight: float = 1.0,
    mask: Tensor | None = None,
) -> Tensor:
    if delta_a.shape != delta_b.shape or delta_a.ndim != 2 or delta_a.shape[-1] != 8:
        raise ValueError("delta variants must have matching shape [N, 8]")
    gate_a = as_column(gate_a, "gate_a")
    gate_b = as_column(gate_b, "gate_b").to(gate_a)
    if gate_a.shape != gate_b.shape or gate_a.shape[0] != delta_a.shape[0]:
        raise ValueError("gate variants must have matching shape [N, 1]")
    delta_term = masked_mean((delta_a - delta_b.to(delta_a)).abs(), mask=mask)
    gate_term = masked_mean((gate_a - gate_b).abs(), mask=mask)
    return delta_term + gate_weight * gate_term


def invariance_loss_from_outputs(
    output_a: Any,
    output_b: Any,
    *,
    gate_weight: float = 1.0,
    mask: Tensor | None = None,
) -> Tensor:
    return appearance_invariance_loss(
        get_value(output_a, "voxel_corner_delta"),
        get_value(output_b, "voxel_corner_delta"),
        get_value(output_a, "voxel_gate"),
        get_value(output_b, "voxel_gate"),
        gate_weight=gate_weight,
        mask=mask,
    )


class AppearanceInvarianceLoss(nn.Module):
    def __init__(self, gate_weight: float = 1.0) -> None:
        super().__init__()
        self.gate_weight = gate_weight

    def forward(
        self,
        delta_a: Tensor,
        delta_b: Tensor,
        gate_a: Tensor,
        gate_b: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        return appearance_invariance_loss(
            delta_a,
            delta_b,
            gate_a,
            gate_b,
            gate_weight=self.gate_weight,
            mask=mask,
        )


InvarianceLoss = AppearanceInvarianceLoss
