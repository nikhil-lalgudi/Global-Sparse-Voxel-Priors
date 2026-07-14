"""Cosine objective for the auxiliary (non-renderer) normal head."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ._utils import masked_mean


def normal_cosine_loss(
    prediction: Tensor,
    target: Tensor,
    *,
    mask: Tensor | None = None,
    weight: Tensor | None = None,
    eps: float = 1e-6,
) -> Tensor:
    if prediction.ndim != 2 or prediction.shape[-1] != 3 or target.shape != prediction.shape:
        raise ValueError("prediction and target normals must both have shape [N, 3]")
    target = target.to(prediction)
    prediction_norm = prediction.norm(dim=-1, keepdim=True)
    target_norm = target.norm(dim=-1, keepdim=True)
    valid = (
        torch.isfinite(prediction).all(dim=-1, keepdim=True)
        & torch.isfinite(target).all(dim=-1, keepdim=True)
        & (prediction_norm > eps)
        & (target_norm > eps)
    )
    if mask is not None:
        mask = mask.reshape(-1, 1).to(device=prediction.device, dtype=torch.bool)
        valid = valid & mask
    cosine = (
        prediction / prediction_norm.clamp_min(eps) * target / target_norm.clamp_min(eps)
    ).sum(dim=-1, keepdim=True)
    return masked_mean(1.0 - cosine.clamp(-1.0, 1.0), weight=weight, mask=valid)


class NormalLoss(nn.Module):
    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
        weight: Tensor | None = None,
    ) -> Tensor:
        return normal_cosine_loss(prediction, target, mask=mask, weight=weight)

