"""Hierarchical global sparse-voxel prior described in Section 7."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn

from ._utils import as_column, get_field
from .confidence_fusion import ConfidenceFusion
from .global_transformer import CoarseGlobalTransformer, GlobalContextOutput
from .heads import PriorHeads
from .local_message_passing import LocalMessagePassingStack
from .outputs import VoxelPriorOutput
from .token_encoder import TokenEncoder


def extract_fusion_inputs(
    batch: Any, reference: Tensor
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    """Extract explicit ambiguity or the five Section 12 evidence values."""

    if reference.shape[0] == 0:
        return None, None, None
    local_ambiguity = get_field(batch, "local_ambiguity", None)
    if local_ambiguity is not None:
        return as_column(local_ambiguity, name="local_ambiguity").to(reference), None, None
    evidence = get_field(batch, "ambiguity_evidence", None)
    if evidence is not None:
        evidence_valid = get_field(batch, "ambiguity_evidence_valid", None)
        return (
            None,
            evidence.to(reference),
            None
            if evidence_valid is None
            else evidence_valid.to(device=reference.device, dtype=torch.bool),
        )

    aliases = (
        (
            "photometric_residual",
            "photo_residual",
            "photo_residual_mean",
            "photometric_residual_mean",
        ),
        ("depth_disagreement", "monocular_depth_disagreement", "depth_residual"),
        (
            "multiview_error",
            "multi_view_error",
            "reprojection_error",
            "multiview_reprojection_error",
        ),
        ("level_uncertainty", "octree_uncertainty"),
        (
            "visibility",
            "normalized_visibility",
            "visibility_count_normalized",
            "visibility_count",
        ),
    )
    feature_names = tuple(get_field(batch, "feature_names", ()) or ())
    voxel_features = get_field(batch, "voxel_features", None)
    columns: list[Tensor] = []
    validity_columns: list[Tensor] = []
    found = False
    masks = get_field(batch, "masks", {}) or {}
    for column_index, names in enumerate(aliases):
        value = None
        selected_name = None
        for name in names:
            value = get_field(batch, name, None)
            if value is not None:
                found = True
                selected_name = name
                break
            if voxel_features is not None and feature_names:
                qualified = f"evidence.{name}"
                try:
                    feature_index = feature_names.index(qualified)
                except ValueError:
                    continue
                value = voxel_features[:, feature_index : feature_index + 1]
                found = True
                selected_name = name
                break
        # Coarse levels are intrinsically less certain. If an explicit level
        # uncertainty was not exported, normalize this signal within each
        # collated scene instead of dropping it from confidence fusion.
        if value is None and column_index == 3:
            levels = get_field(batch, "voxel_levels", None)
            if levels is not None:
                levels = as_column(levels, name="voxel_levels").to(reference)
                scene_index = get_field(batch, "batch_index", None)
                value = torch.empty_like(levels)
                if scene_index is None:
                    level_min, level_max = levels.amin(), levels.amax()
                    value = (level_max - levels) / (level_max - level_min).clamp_min(1.0)
                else:
                    scene_index = scene_index.reshape(-1).to(reference.device)
                    for scene in torch.unique(scene_index, sorted=True):
                        selected = scene_index == scene
                        scene_levels = levels[selected]
                        level_min, level_max = scene_levels.amin(), scene_levels.amax()
                        value[selected] = (level_max - scene_levels) / (
                            level_max - level_min
                        ).clamp_min(1.0)
                found = True
                selected_name = "level_uncertainty"
        validity = None
        if value is not None and column_index == 3:
            validity = torch.ones(reference.shape[0], 1, dtype=torch.bool, device=reference.device)
        elif value is not None:
            validity_names = [
                *(f"has_evidence_{name}" for name in names),
                *(f"evidence_valid_{name}" for name in names),
            ]
            if column_index == 1:
                validity_names.append("has_depth_prior")
            elif column_index == 2:
                validity_names.append("has_multiview")
            elif column_index == 4:
                validity_names.append("has_visibility")
            if isinstance(masks, dict):
                validity = next(
                    (masks[name] for name in validity_names if name in masks), None
                )
            if validity is None and selected_name is not None:
                validity = torch.isfinite(as_column(value, name=selected_name))
            hidden_name = (
                "masked_photometric"
                if column_index in {0, 2}
                else "masked_depth"
                if column_index == 1
                else None
            )
            if hidden_name is not None and isinstance(masks, dict):
                hidden = masks.get(hidden_name)
                if hidden is not None:
                    observed = as_column(validity, name=f"{names[0]}_valid").bool()
                    validity = observed & ~as_column(
                        hidden, name=hidden_name
                    ).to(device=observed.device, dtype=torch.bool)
        columns.append(
            reference.new_zeros(reference.shape[0], 1)
            if value is None
            else as_column(value, name=names[0]).to(reference)
        )
        validity_columns.append(
            torch.zeros(reference.shape[0], 1, dtype=torch.bool, device=reference.device)
            if validity is None
            else as_column(validity, name=f"{names[0]}_valid").to(
                device=reference.device, dtype=torch.bool
            )
        )
    return (
        (None, torch.cat(columns, dim=-1), torch.cat(validity_columns, dim=-1))
        if found
        else (None, None, None)
    )


def extract_base_normal(batch: Any, reference: Tensor) -> Tensor | None:
    for name in ("voxel_normals", "normals", "input_normals"):
        value = get_field(batch, name, None)
        if value is not None:
            value = value.to(reference)
            if value.shape != (reference.shape[0], 3):
                raise ValueError(f"{name} must have shape [N, 3], got {tuple(value.shape)}")
            return value
    return None


class GlobalSparseVoxelPrior(nn.Module):
    """Local encode -> coarse global attention -> local refinement prior."""

    def __init__(
        self,
        input_dim: int | None = None,
        *,
        voxel_feature_dim: int | None = None,
        hidden_dim: int = 128,
        token_width: int | None = None,
        num_pre_local_blocks: int = 2,
        num_post_local_blocks: int = 2,
        num_global_layers: int = 4,
        num_attention_heads: int = 8,
        mlp_ratio: int = 4,
        num_edge_types: int = 8,
        edge_attr_dim: int = 0,
        max_global_tokens: int = 512,
        max_levels: int = 32,
        delta_max: float = 0.5,
        predict_normals: bool = False,
        dropout: float = 0.0,
        confidence_fusion: str = "full",
        ambiguity_coefficients: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if input_dim is None:
            input_dim = voxel_feature_dim
        elif voxel_feature_dim is not None and input_dim != voxel_feature_dim:
            raise ValueError("input_dim and voxel_feature_dim disagree")
        if input_dim is None:
            raise TypeError("input_dim (the voxel feature width) is required")
        if token_width is not None:
            hidden_dim = token_width
        block_kwargs = {
            "hidden_dim": hidden_dim,
            "num_edge_types": num_edge_types,
            "edge_attr_dim": edge_attr_dim,
            "expansion": 2,
            "dropout": dropout,
        }
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.token_encoder = TokenEncoder(
            input_dim, hidden_dim, max_levels=max_levels, dropout=dropout
        )
        self.pre_local = LocalMessagePassingStack(num_pre_local_blocks, **block_kwargs)
        self.global_transformer = CoarseGlobalTransformer(
            hidden_dim,
            num_layers=num_global_layers,
            num_heads=num_attention_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            max_global_tokens=max_global_tokens,
        )
        self.broadcast_fusion = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim),
            nn.Linear(3 * hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.post_local = LocalMessagePassingStack(num_post_local_blocks, **block_kwargs)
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

    def encode(self, batch: Any) -> tuple[Tensor, GlobalContextOutput]:
        local = self.pre_local(self.token_encoder(batch), batch)
        global_output = self.global_transformer(local, batch)
        fused = self.broadcast_fusion(
            torch.cat((local, global_output.fine_context, local * global_output.fine_context), dim=-1)
        )
        return self.post_local(fused, batch), global_output

    def forward(self, batch: Any) -> VoxelPriorOutput:
        latent, global_output = self.encode(batch)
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
            coarse_latent=global_output.coarse_tokens,
            fine_to_coarse_token=global_output.fine_to_token,
        )


HierarchicalPrior = GlobalSparseVoxelPrior
