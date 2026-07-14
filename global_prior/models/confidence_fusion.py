"""Fuse learned update gates with local ambiguity and predictive confidence."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ._utils import as_column


def predictive_confidence(log_variance: Tensor) -> Tensor:
    """Compute ``exp(-variance)`` without overflow or NaNs."""

    log_variance = torch.nan_to_num(log_variance, nan=8.0, posinf=15.0, neginf=-15.0)
    variance = log_variance.clamp(-15.0, 15.0).exp()
    return (-variance).exp()


class ConfidenceFusion(nn.Module):
    """Section 12 confidence fusion with all required ablation modes.

    Evidence columns are, in order: photometric residual, depth disagreement,
    multiview error, level uncertainty, and visibility. Callers may instead
    supply a pre-normalized ``local_ambiguity`` directly.
    """

    valid_modes = {
        "none",
        "no_gating",
        "learned_only",
        "heuristic_only",
        "learned_confidence",
        "full",
    }

    def __init__(self, mode: str = "full", *, learnable_heuristic: bool = True) -> None:
        super().__init__()
        if mode not in self.valid_modes:
            raise ValueError(f"unknown confidence fusion mode {mode!r}")
        self.mode = mode
        initial = torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0])
        if learnable_heuristic:
            self.evidence_weights = nn.Parameter(initial)
            self.evidence_bias = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("evidence_weights", initial)
            self.register_buffer("evidence_bias", torch.tensor(0.0))

    def ambiguity(
        self,
        learned_gate: Tensor,
        *,
        local_ambiguity: Tensor | None = None,
        evidence: Tensor | None = None,
    ) -> Tensor:
        if local_ambiguity is not None:
            ambiguity = as_column(local_ambiguity, name="local_ambiguity").to(learned_gate)
            return torch.nan_to_num(ambiguity, nan=1.0).clamp(0.0, 1.0)
        if evidence is None:
            # Absence of an evidence stream should not attenuate an otherwise
            # valid learned correction.
            return torch.ones_like(learned_gate)
        if evidence.ndim != 2 or evidence.shape[1] != 5 or evidence.shape[0] != learned_gate.shape[0]:
            raise ValueError(f"evidence must have shape [N, 5], got {tuple(evidence.shape)}")
        evidence = torch.nan_to_num(evidence.to(learned_gate), nan=0.0, posinf=20.0, neginf=-20.0)
        return (evidence * self.evidence_weights.to(evidence)).sum(-1, keepdim=True).add(
            self.evidence_bias.to(evidence)
        ).sigmoid()

    def forward(
        self,
        learned_gate: Tensor,
        log_variance: Tensor,
        *,
        local_ambiguity: Tensor | None = None,
        evidence: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        learned_gate = torch.nan_to_num(learned_gate, nan=0.0).clamp(0.0, 1.0)
        confidence = predictive_confidence(log_variance).to(learned_gate)
        ambiguity = self.ambiguity(
            learned_gate, local_ambiguity=local_ambiguity, evidence=evidence
        )
        if self.mode in {"none", "no_gating"}:
            fused = torch.ones_like(learned_gate)
        elif self.mode == "learned_only":
            fused = learned_gate
        elif self.mode == "heuristic_only":
            fused = ambiguity
        elif self.mode == "learned_confidence":
            fused = learned_gate * confidence
        else:
            fused = learned_gate * ambiguity * confidence
        return fused.clamp(0.0, 1.0), confidence, ambiguity

