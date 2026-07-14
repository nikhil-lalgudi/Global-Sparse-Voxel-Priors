"""Supervise the learned gate from actual target correction necessity."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ._utils import as_column, masked_mean


def correction_necessity_target(
    input_corner_logits: Tensor,
    target_corner_logits: Tensor,
    *,
    tau: float = 0.25,
    corner_mask: Tensor | None = None,
) -> Tensor:
    if tau <= 0:
        raise ValueError("tau must be positive")
    if input_corner_logits.shape != target_corner_logits.shape or input_corner_logits.ndim != 2:
        raise ValueError("input and target corner logits must have matching shape [N, C]")
    difference = (input_corner_logits - target_corner_logits.to(input_corner_logits)).abs()
    valid = torch.isfinite(difference)
    if corner_mask is not None:
        valid = valid & torch.broadcast_to(corner_mask.bool(), difference.shape)
    count = valid.sum(dim=-1, keepdim=True)
    mean_error = torch.where(valid, difference, torch.zeros_like(difference)).sum(
        dim=-1, keepdim=True
    ) / count.clamp_min(1)
    target = (mean_error / tau).clamp(0.0, 1.0)
    return torch.where(count > 0, target, torch.zeros_like(target))


def gather_grid_corners(grid_logits: Tensor, vox_key: Tensor) -> tuple[Tensor, Tensor]:
    grid_logits = as_column(grid_logits, "grid_logits")[:, 0]
    if vox_key.ndim != 2 or vox_key.shape[-1] != 8:
        raise ValueError("vox_key must have shape [N, 8]")
    keys = vox_key.long()
    valid = (keys >= 0) & (keys < grid_logits.shape[0])
    safe_keys = keys.clamp(0, max(grid_logits.shape[0] - 1, 0))
    if grid_logits.shape[0] == 0:
        return grid_logits.new_zeros(keys.shape), valid
    gathered = grid_logits[safe_keys]
    return torch.where(valid, gathered, torch.zeros_like(gathered)), valid


def gate_supervision_loss(
    gate: Tensor,
    target: Tensor,
    *,
    mask: Tensor | None = None,
    kind: str = "bce",
    eps: float = 1e-6,
) -> Tensor:
    gate = as_column(gate, "gate")
    target = as_column(target, "target").to(gate).clamp(0.0, 1.0)
    if gate.shape != target.shape:
        raise ValueError("gate and target must have the same shape")
    if kind == "bce":
        loss = F.binary_cross_entropy(gate.clamp(eps, 1.0 - eps), target, reduction="none")
    elif kind == "smooth_l1":
        loss = F.smooth_l1_loss(gate, target, reduction="none")
    else:
        raise ValueError(f"unknown gate loss {kind!r}")
    return masked_mean(loss, mask=mask)


class GateSupervisionLoss(nn.Module):
    def __init__(self, kind: str = "bce", tau: float = 0.25) -> None:
        super().__init__()
        self.kind = kind
        self.tau = tau

    def forward(
        self,
        gate: Tensor,
        target: Tensor | None = None,
        *,
        input_corner_logits: Tensor | None = None,
        target_corner_logits: Tensor | None = None,
        corner_mask: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        if target is None:
            if input_corner_logits is None or target_corner_logits is None:
                raise ValueError("provide target or both input_corner_logits and target_corner_logits")
            target = correction_necessity_target(
                input_corner_logits,
                target_corner_logits,
                tau=self.tau,
                corner_mask=corner_mask,
            )
        return gate_supervision_loss(gate, target, mask=mask, kind=self.kind)


GateLoss = GateSupervisionLoss

