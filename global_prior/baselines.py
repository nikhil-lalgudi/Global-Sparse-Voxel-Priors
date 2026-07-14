"""Non-learned B0/B1 diagnostics used alongside learned prior baselines."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor, nn

from .models.outputs import VoxelPriorOutput


def _get(batch: Any, name: str, default: Any = None) -> Any:
    if isinstance(batch, Mapping):
        return batch.get(name, default)
    return getattr(batch, name, default)


def gather_input_corners(batch: Any) -> Tensor:
    logits = _get(batch, "input_grid_logits")
    keys = _get(batch, "vox_key")
    if logits is None or keys is None:
        raise AttributeError("batch must expose input_grid_logits and vox_key")
    return logits.reshape(-1)[keys.long()]


def parent_sibling_average_delta(batch: Any) -> tuple[Tensor, Tensor]:
    """B1 proposal: active-parent mean, then sibling mean as fallback."""

    corners = gather_input_corners(batch)
    n = corners.shape[0]
    parent = _get(batch, "parent_index")
    if parent is None:
        parent = torch.full((n,), -1, dtype=torch.long, device=corners.device)
    parent = parent.reshape(-1).long().to(corners.device)
    target_corners = corners.clone()
    has_context = parent >= 0
    if has_context.any():
        target_corners[has_context] = corners[parent[has_context]]

    edge_index = _get(batch, "edge_index")
    edge_type = _get(batch, "edge_type")
    if edge_index is not None and edge_type is not None:
        sibling = edge_type.reshape(-1).to(corners.device) == 1
        if sibling.any():
            source = edge_index[0, sibling].long()
            destination = edge_index[1, sibling].long()
            total = torch.zeros_like(corners)
            count = corners.new_zeros(n, 1)
            total.index_add_(0, source, corners[destination])
            count.index_add_(0, source, corners.new_ones(source.numel(), 1))
            use_sibling = (~has_context) & (count[:, 0] > 0)
            target_corners[use_sibling] = total[use_sibling] / count[use_sibling]
            has_context |= use_sibling
    return target_corners - corners, has_context[:, None].to(corners.dtype)


class ParentAveragingBaseline(nn.Module):
    """B1 output-compatible baseline with no trainable parameters."""

    def forward(self, batch: Any) -> VoxelPriorOutput:
        delta, context_gate = parent_sibling_average_delta(batch)
        masks = _get(batch, "masks", {}) or {}
        training_mask = (
            masks.get("training_mask") if isinstance(masks, Mapping) else None
        )
        if training_mask is not None:
            context_gate = context_gate * training_mask.reshape(-1, 1).to(context_gate)
        else:
            # B1 is a masked-recovery baseline, not an unconditional smoother.
            context_gate = torch.zeros_like(context_gate)
        latent = torch.cat([delta.mean(-1, keepdim=True), context_gate], dim=-1)
        return VoxelPriorOutput(
            voxel_corner_delta=delta,
            voxel_gate=context_gate,
            log_variance=torch.zeros_like(context_gate),
            auxiliary_normal=None,
            latent=latent,
            fused_gate=context_gate,
            prior_confidence=torch.ones_like(context_gate),
            local_ambiguity=context_gate,
        )


class NoPriorBaseline(nn.Module):
    """B0 diagnostic that proposes exactly zero geometry change."""

    def forward(self, batch: Any) -> VoxelPriorOutput:
        corners = gather_input_corners(batch)
        n = corners.shape[0]
        zero_gate = corners.new_zeros(n, 1)
        return VoxelPriorOutput(
            voxel_corner_delta=torch.zeros_like(corners),
            voxel_gate=zero_gate,
            log_variance=torch.zeros_like(zero_gate),
            auxiliary_normal=None,
            latent=zero_gate,
            fused_gate=zero_gate,
            prior_confidence=torch.ones_like(zero_gate),
            local_ambiguity=zero_gate,
        )
