"""Bounded geometry, gate, variance, and auxiliary-normal heads."""

from __future__ import annotations

from torch import Tensor, nn

from ._utils import safe_normalize


def _head(hidden_dim: int, output_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


class DensityCorrectionHead(nn.Module):
    """Predict eight bounded per-corner density-logit residuals."""

    def __init__(self, hidden_dim: int = 128, *, delta_max: float = 0.5, dropout: float = 0.0) -> None:
        super().__init__()
        if delta_max <= 0:
            raise ValueError("delta_max must be positive")
        self.delta_max = float(delta_max)
        self.network = _head(hidden_dim, 8, dropout)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.delta_max * self.network(hidden).tanh()


class ConfidenceGateHead(nn.Module):
    def __init__(self, hidden_dim: int = 128, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.network = _head(hidden_dim, 1, dropout)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.network(hidden).sigmoid()


class PredictiveUncertaintyHead(nn.Module):
    """Predict log variance in a finite range to keep exponentials stable."""

    def __init__(
        self,
        hidden_dim: int = 128,
        *,
        min_log_variance: float = -10.0,
        max_log_variance: float = 8.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min_log_variance >= max_log_variance:
            raise ValueError("min_log_variance must be smaller than max_log_variance")
        self.network = _head(hidden_dim, 1, dropout)
        self.midpoint = 0.5 * (min_log_variance + max_log_variance)
        self.half_range = 0.5 * (max_log_variance - min_log_variance)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.midpoint + self.half_range * self.network(hidden).tanh()


class AuxiliaryNormalHead(nn.Module):
    """Predict a normalized auxiliary normal, never a renderer overwrite."""

    def __init__(self, hidden_dim: int = 128, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.network = _head(hidden_dim, 3, dropout)

    def forward(self, hidden: Tensor, base_normal: Tensor | None = None) -> Tensor:
        delta = self.network(hidden)
        if base_normal is None:
            return safe_normalize(delta)
        if base_normal.shape != delta.shape:
            raise ValueError(f"base_normal must have shape {tuple(delta.shape)}, got {tuple(base_normal.shape)}")
        return safe_normalize(base_normal.to(delta) + delta)


class PriorHeads(nn.Module):
    """The complete MVP output-head collection."""

    def __init__(
        self,
        hidden_dim: int = 128,
        *,
        delta_max: float = 0.5,
        predict_normals: bool = False,
        dropout: float = 0.0,
        min_log_variance: float = -10.0,
        max_log_variance: float = 8.0,
    ) -> None:
        super().__init__()
        self.density = DensityCorrectionHead(hidden_dim, delta_max=delta_max, dropout=dropout)
        self.gate = ConfidenceGateHead(hidden_dim, dropout=dropout)
        self.uncertainty = PredictiveUncertaintyHead(
            hidden_dim,
            min_log_variance=min_log_variance,
            max_log_variance=max_log_variance,
            dropout=dropout,
        )
        self.normal = AuxiliaryNormalHead(hidden_dim, dropout=dropout) if predict_normals else None

    def forward(
        self, hidden: Tensor, base_normal: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        normal = self.normal(hidden, base_normal) if self.normal is not None else None
        return self.density(hidden), self.gate(hidden), self.uncertainty(hidden), normal


GateHead = ConfidenceGateHead
UncertaintyHead = PredictiveUncertaintyHead
NormalHead = AuxiliaryNormalHead

