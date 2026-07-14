"""Stable model output contract shared by full and baseline priors."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass
class VoxelPriorOutput:
    voxel_corner_delta: Tensor
    voxel_gate: Tensor
    log_variance: Tensor
    auxiliary_normal: Tensor | None
    latent: Tensor
    # Extensions preserve the Section 15 fields while making confidence-fusion
    # ablations and global-token diagnostics available without side channels.
    fused_gate: Tensor | None = None
    prior_confidence: Tensor | None = None
    local_ambiguity: Tensor | None = None
    coarse_latent: Tensor | None = None
    fine_to_coarse_token: Tensor | None = None

    @property
    def effective_corner_delta(self) -> Tensor:
        gate = self.fused_gate if self.fused_gate is not None else self.voxel_gate
        return self.voxel_corner_delta * gate

    @property
    def learned_gate(self) -> Tensor:
        return self.voxel_gate


