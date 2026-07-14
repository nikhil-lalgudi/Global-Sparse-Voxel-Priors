"""Regularize geometry changes more strongly in reliable local regions."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ._utils import as_column, masked_mean


def correction_regularization_loss(
    correction: Tensor,
    local_ambiguity: Tensor | None = None,
    *,
    mask: Tensor | None = None,
) -> Tensor:
    if correction.ndim != 2 or correction.shape[-1] != 8:
        raise ValueError("correction must have shape [N, 8]")
    if local_ambiguity is None:
        reliability = correction.new_ones(correction.shape[0], 1)
    else:
        ambiguity = as_column(local_ambiguity, "local_ambiguity").to(correction)
        reliability = 1.0 - torch.nan_to_num(ambiguity, nan=0.0).clamp(0.0, 1.0)
    return masked_mean(correction.abs(), weight=reliability, mask=mask)


class CorrectionRegularizationLoss(nn.Module):
    def forward(
        self,
        correction: Tensor,
        local_ambiguity: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        return correction_regularization_loss(correction, local_ambiguity, mask=mask)


CorrectionLoss = CorrectionRegularizationLoss

