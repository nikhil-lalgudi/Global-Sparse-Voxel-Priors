"""Fuse learned update gates with local ambiguity and predictive confidence."""

from __future__ import annotations

from collections.abc import Sequence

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

    def __init__(
        self,
        mode: str = "full",
        *,
        learnable_heuristic: bool = True,
        ambiguity_coefficients: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if mode not in self.valid_modes:
            raise ValueError(f"unknown confidence fusion mode {mode!r}")
        self.mode = mode
        coefficients = (
            tuple(float(value) for value in ambiguity_coefficients)
            if ambiguity_coefficients is not None
            else (1.0, 1.0, 1.0, 1.0, 1.0)
        )
        if len(coefficients) != 5 or any(value < 0 for value in coefficients):
            raise ValueError("ambiguity_coefficients must contain five non-negative values")
        # Visibility is evidence against ambiguity, hence its negative sign in
        # the Section 12 linear heuristic.
        initial = torch.tensor((*coefficients[:4], -coefficients[4]))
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
        evidence_valid: Tensor | None = None,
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
        evidence = evidence.to(learned_gate)
        finite = torch.isfinite(evidence)
        if evidence_valid is None:
            valid = finite
        else:
            if evidence_valid.shape != evidence.shape:
                raise ValueError(
                    "evidence_valid must have the same shape as evidence, got "
                    f"{tuple(evidence_valid.shape)}"
                )
            valid = evidence_valid.to(device=evidence.device, dtype=torch.bool) & finite
        safe = torch.nan_to_num(evidence, nan=0.0, posinf=20.0, neginf=-20.0)
        score = (safe * valid.to(safe) * self.evidence_weights.to(safe)).sum(
            -1, keepdim=True
        ).add(
            self.evidence_bias.to(evidence)
        )
        ambiguity = score.sigmoid()
        # With no observed heuristic term, preserve the learned update instead
        # of treating a vector of placeholder zeros as 50% confidence.
        return torch.where(valid.any(dim=-1, keepdim=True), ambiguity, torch.ones_like(ambiguity))

    def forward(
        self,
        learned_gate: Tensor,
        log_variance: Tensor,
        *,
        local_ambiguity: Tensor | None = None,
        evidence: Tensor | None = None,
        evidence_valid: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        learned_gate = torch.nan_to_num(learned_gate, nan=0.0).clamp(0.0, 1.0)
        confidence = predictive_confidence(log_variance).to(learned_gate)
        ambiguity = self.ambiguity(
            learned_gate,
            local_ambiguity=local_ambiguity,
            evidence=evidence,
            evidence_valid=evidence_valid,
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
