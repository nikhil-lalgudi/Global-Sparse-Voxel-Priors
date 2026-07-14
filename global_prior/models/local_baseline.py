"""Mandatory local-graph and independent-token learned-prior baselines."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torch import Tensor, nn

from .confidence_fusion import ConfidenceFusion
from .heads import PriorHeads
from .hierarchical_prior import extract_base_normal, extract_fusion_inputs
from .local_message_passing import LocalMessagePassingStack
from .outputs import VoxelPriorOutput
from .token_encoder import TokenEncoder


class _ResidualTokenBlock(nn.Module):
    def __init__(self, hidden_dim: int, expansion: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(hidden_dim, expansion * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.network(self.norm(hidden))


class _BaselineOutputMixin:
    heads: PriorHeads
    confidence_fusion: ConfidenceFusion

    def _output(self, latent: Tensor, batch: Any) -> VoxelPriorOutput:
        delta, learned_gate, log_variance, normal = self.heads(
            latent, extract_base_normal(batch, latent)
        )
        local_ambiguity, evidence, evidence_valid = extract_fusion_inputs(
            batch, learned_gate
        )
        fused_gate, confidence, ambiguity = self.confidence_fusion(
            learned_gate,
            log_variance,
            local_ambiguity=local_ambiguity,
            evidence=evidence,
            evidence_valid=evidence_valid,
        )
        return VoxelPriorOutput(
            voxel_corner_delta=delta,
            voxel_gate=learned_gate,
            log_variance=log_variance,
            auxiliary_normal=normal,
            latent=latent,
            fused_gate=fused_gate,
            prior_confidence=confidence,
            local_ambiguity=ambiguity,
        )


class PerTokenMLPBaseline(nn.Module, _BaselineOutputMixin):
    """B2: each voxel is processed independently, with no graph context."""

    def __init__(
        self,
        input_dim: int,
        *,
        hidden_dim: int = 128,
        num_blocks: int = 4,
        max_levels: int = 32,
        delta_max: float = 0.5,
        predict_normals: bool = False,
        dropout: float = 0.0,
        confidence_fusion: str = "full",
        ambiguity_coefficients: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.token_encoder = TokenEncoder(
            input_dim, hidden_dim, max_levels=max_levels, dropout=dropout
        )
        self.blocks = nn.ModuleList(
            _ResidualTokenBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.heads = PriorHeads(
            hidden_dim,
            delta_max=delta_max,
            predict_normals=predict_normals,
            dropout=dropout,
        )
        self.confidence_fusion = ConfidenceFusion(
            confidence_fusion,
            ambiguity_coefficients=ambiguity_coefficients,
        )

    def forward(self, batch: Any) -> VoxelPriorOutput:
        hidden = self.token_encoder(batch)
        for block in self.blocks:
            hidden = block(hidden)
        return self._output(self.final_norm(hidden), batch)


class LocalBaseline(nn.Module, _BaselineOutputMixin):
    """B3/A1: typed local graph network without a coarse global branch."""

    def __init__(
        self,
        input_dim: int,
        *,
        hidden_dim: int = 128,
        num_local_blocks: int = 4,
        num_capacity_blocks: int = 8,
        num_edge_types: int = 8,
        edge_attr_dim: int = 0,
        max_levels: int = 32,
        delta_max: float = 0.5,
        predict_normals: bool = False,
        dropout: float = 0.0,
        confidence_fusion: str = "full",
        ambiguity_coefficients: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.token_encoder = TokenEncoder(
            input_dim, hidden_dim, max_levels=max_levels, dropout=dropout
        )
        self.local = LocalMessagePassingStack(
            num_local_blocks,
            hidden_dim=hidden_dim,
            num_edge_types=num_edge_types,
            edge_attr_dim=edge_attr_dim,
            dropout=dropout,
        )
        # These token-wise blocks make capacity matching possible without
        # accidentally introducing nonlocal information.
        self.capacity = nn.ModuleList(
            _ResidualTokenBlock(hidden_dim, dropout=dropout) for _ in range(num_capacity_blocks)
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.heads = PriorHeads(
            hidden_dim,
            delta_max=delta_max,
            predict_normals=predict_normals,
            dropout=dropout,
        )
        self.confidence_fusion = ConfidenceFusion(
            confidence_fusion,
            ambiguity_coefficients=ambiguity_coefficients,
        )

    def forward(self, batch: Any) -> VoxelPriorOutput:
        hidden = self.local(self.token_encoder(batch), batch)
        for block in self.capacity:
            hidden = block(hidden)
        return self._output(self.final_norm(hidden), batch)


LocalGraphPrior = LocalBaseline
PerVoxelMLPBaseline = PerTokenMLPBaseline
