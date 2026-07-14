"""Heteroscedastic predictive-uncertainty objective."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ._utils import as_column, masked_mean


def heteroscedastic_uncertainty_loss(
    log_variance: Tensor,
    error: Tensor,
    *,
    mask: Tensor | None = None,
    min_log_variance: float = -10.0,
    max_log_variance: float = 10.0,
) -> Tensor:
    log_variance = as_column(log_variance, "log_variance")
    if error.ndim == 1:
        error = error[:, None]
    elif error.ndim > 2:
        raise ValueError("error must have shape [N], [N, 1], or [N, C]")
    if error.shape[0] != log_variance.shape[0]:
        raise ValueError("error and log_variance must have the same leading dimension")
    if error.shape[1] != 1:
        error = error.abs().mean(dim=-1, keepdim=True)
    error = torch.nan_to_num(error.to(log_variance), nan=0.0, posinf=1e6).clamp_min(0.0)
    stable_log_variance = torch.nan_to_num(
        log_variance, nan=max_log_variance, posinf=max_log_variance, neginf=min_log_variance
    ).clamp(min_log_variance, max_log_variance)
    objective = (-stable_log_variance).exp() * error + stable_log_variance
    return masked_mean(objective, mask=mask)


class HeteroscedasticUncertaintyLoss(nn.Module):
    def __init__(self, min_log_variance: float = -10.0, max_log_variance: float = 10.0) -> None:
        super().__init__()
        self.min_log_variance = min_log_variance
        self.max_log_variance = max_log_variance

    def forward(self, log_variance: Tensor, error: Tensor, mask: Tensor | None = None) -> Tensor:
        return heteroscedastic_uncertainty_loss(
            log_variance,
            error,
            mask=mask,
            min_log_variance=self.min_log_variance,
            max_log_variance=self.max_log_variance,
        )


UncertaintyLoss = HeteroscedasticUncertaintyLoss

