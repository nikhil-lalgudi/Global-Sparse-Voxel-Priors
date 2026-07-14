"""Coarse pooling, capped scene-level attention, and fine-token broadcast."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from ._utils import as_column, as_vector, get_field, get_mask, segment_max, segment_mean, segment_sum


@dataclass
class GlobalContextOutput:
    """Outputs useful to both the decoder and architecture diagnostics."""

    fine_context: Tensor
    coarse_tokens: Tensor
    fine_to_token: Tensor
    token_positions: Tensor
    token_batch: Tensor
    token_counts: Tensor


class CoarseGlobalTransformer(nn.Module):
    """Perform global attention over a bounded number of pooled octree cells.

    If a scene has more than ``max_global_tokens`` ancestor cells, important
    representatives are selected and every remaining cell is assigned to its
    closest representative. The representative is then re-pooled from all of
    its assigned cells; no fine voxel is silently discarded.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        *,
        num_layers: int = 4,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        max_global_tokens: int = 512,
        assignment_chunk_size: int = 4096,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_layers < 0 or num_heads <= 0:
            raise ValueError("invalid transformer dimensions")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if max_global_tokens <= 0:
            raise ValueError("max_global_tokens must be positive")
        self.hidden_dim = hidden_dim
        self.max_global_tokens = max_global_tokens
        self.assignment_chunk_size = assignment_chunk_size
        self.pool_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.repool_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # xyz, log coarse size, log count, uncertainty, surface probability
        self.position_encoder = nn.Sequential(
            nn.Linear(7, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        if num_layers:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=mlp_ratio * hidden_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer: nn.Module | None = nn.TransformerEncoder(
                layer,
                num_layers=num_layers,
                norm=nn.LayerNorm(hidden_dim),
                enable_nested_tensor=False,
            )
        else:
            self.transformer = None

    @staticmethod
    def _optional_column(batch: Any, names: tuple[str, ...], reference: Tensor) -> Tensor:
        for name in names:
            value = get_field(batch, name, None)
            if value is not None:
                return as_column(value, name=name).to(reference)
        feature_names = tuple(get_field(batch, "feature_names", ()) or ())
        features = get_field(batch, "voxel_features", None)
        if feature_names and features is not None:
            candidates = (
                "evidence.photo_residual_mean",
                "evidence.depth_residual",
                "evidence.multiview_reprojection_error",
            )
            indices = [feature_names.index(name) for name in candidates if name in feature_names]
            if indices:
                return features[:, indices].to(reference).mean(dim=-1, keepdim=True)
        levels = get_field(batch, "voxel_levels", None)
        if levels is not None:
            levels = as_column(levels, name="voxel_levels").to(reference)
            batch_index = get_field(batch, "batch_index", None)
            result = torch.empty_like(levels)
            if batch_index is None:
                result = (levels.amax() - levels) / (levels.amax() - levels.amin()).clamp_min(1.0)
            else:
                batch_index = as_vector(batch_index, name="batch_index").to(reference.device)
                for scene in torch.unique(batch_index, sorted=True):
                    selected = batch_index == scene
                    selected_levels = levels[selected]
                    result[selected] = (selected_levels.amax() - selected_levels) / (
                        selected_levels.amax() - selected_levels.amin()
                    ).clamp_min(1.0)
            return result
        return reference.new_zeros(reference.shape[0], 1)

    def _assign_groups_to_tokens(
        self,
        group_positions: Tensor,
        group_batch: Tensor,
        group_stats: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return group-to-token map, representative groups, and token scenes."""

        num_groups = group_positions.shape[0]
        mapping = torch.empty(num_groups, device=group_positions.device, dtype=torch.long)
        representative_parts: list[Tensor] = []
        token_batch_parts: list[Tensor] = []
        token_offset = 0
        for scene in torch.unique(group_batch, sorted=True):
            groups = torch.nonzero(group_batch == scene, as_tuple=False).flatten()
            count = groups.numel()
            if count <= self.max_global_tokens:
                selected = groups
                local_assignment = torch.arange(count, device=groups.device)
            else:
                # uncertainty + surface likelihood dominate; occupancy resolves
                # otherwise ambiguous choices. Stable sorting makes ties depend
                # only on the sorted ancestor key, not input voxel order.
                score = group_stats[groups, 1] + group_stats[groups, 2] + 0.05 * group_stats[groups, 0]
                selected_local = torch.argsort(score, descending=True, stable=True)[: self.max_global_tokens]
                selected = groups[selected_local]
                assignment_parts: list[Tensor] = []
                selected_positions = group_positions[selected]
                for start in range(0, count, self.assignment_chunk_size):
                    chunk = group_positions[groups[start : start + self.assignment_chunk_size]]
                    assignment_parts.append(torch.cdist(chunk.float(), selected_positions.float()).argmin(dim=1))
                local_assignment = torch.cat(assignment_parts).to(groups.device)
            mapping[groups] = local_assignment + token_offset
            representative_parts.append(selected)
            token_batch_parts.append(torch.full((selected.numel(),), scene, device=groups.device, dtype=torch.long))
            token_offset += selected.numel()
        return mapping, torch.cat(representative_parts), torch.cat(token_batch_parts)

    def _run_transformer(self, tokens: Tensor, token_batch: Tensor) -> Tensor:
        if self.transformer is None or tokens.shape[0] == 0:
            return tokens
        scenes = torch.unique(token_batch, sorted=True)
        lengths = [int((token_batch == scene).sum()) for scene in scenes]
        max_length = max(lengths)
        padded = tokens.new_zeros(len(lengths), max_length, self.hidden_dim)
        padding_mask = torch.ones(len(lengths), max_length, device=tokens.device, dtype=torch.bool)
        scene_indices: list[Tensor] = []
        for row, scene in enumerate(scenes):
            indices = torch.nonzero(token_batch == scene, as_tuple=False).flatten()
            scene_indices.append(indices)
            padded[row, : indices.numel()] = tokens[indices]
            padding_mask[row, : indices.numel()] = False
        transformed = self.transformer(padded, src_key_padding_mask=padding_mask)
        output = torch.empty_like(tokens)
        for row, indices in enumerate(scene_indices):
            output[indices] = transformed[row, : indices.numel()]
        return output

    def forward(self, hidden: Tensor, batch: Any) -> GlobalContextOutput:
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden_dim:
            raise ValueError(f"hidden must have shape [N, {self.hidden_dim}], got {tuple(hidden.shape)}")
        n = hidden.shape[0]
        if n == 0:
            empty_index = torch.empty(0, device=hidden.device, dtype=torch.long)
            return GlobalContextOutput(
                fine_context=hidden,
                coarse_tokens=hidden,
                fine_to_token=empty_index,
                token_positions=hidden.new_empty(0, 3),
                token_batch=empty_index,
                token_counts=hidden.new_empty(0, 1),
            )

        positions = get_field(batch, "voxel_positions", hidden.new_zeros(n, 3)).to(hidden)
        sizes = as_column(get_field(batch, "voxel_sizes", hidden.new_ones(n, 1)), name="voxel_sizes").to(hidden)
        coarse_index = as_vector(
            get_field(batch, "coarse_index", torch.arange(n, device=hidden.device)), name="coarse_index"
        ).to(device=hidden.device, dtype=torch.long)
        batch_index = as_vector(
            get_field(batch, "batch_index", torch.zeros(n, device=hidden.device, dtype=torch.long)),
            name="batch_index",
        ).to(device=hidden.device, dtype=torch.long)
        if coarse_index.numel() != n or batch_index.numel() != n:
            raise ValueError("coarse_index and batch_index must have one entry per voxel")

        keys = torch.stack((batch_index, coarse_index), dim=-1)
        unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True, dim=0)
        num_groups = unique_keys.shape[0]
        group_batch = unique_keys[:, 0]
        counts = segment_sum(hidden.new_ones(n, 1), inverse, num_groups)
        mean_hidden = segment_mean(hidden, inverse, num_groups)
        max_hidden = segment_max(hidden, inverse, num_groups)
        group_positions = segment_mean(positions, inverse, num_groups)
        group_sizes = segment_mean(sizes, inverse, num_groups)

        uncertainty = self._optional_column(
            batch, ("local_uncertainty", "voxel_uncertainty", "uncertainty"), hidden
        )
        surface = get_mask(batch, "is_surface_candidate", hidden)
        group_uncertainty = segment_mean(uncertainty, inverse, num_groups)
        group_surface = segment_mean(surface, inverse, num_groups)
        group_stats = torch.cat((counts.log1p(), group_uncertainty, group_surface), dim=-1)

        group_tokens = self.pool_mlp(torch.cat((mean_hidden, max_hidden, group_stats), dim=-1))
        group_to_token, _, token_batch = self._assign_groups_to_tokens(
            group_positions, group_batch, group_stats
        )
        num_tokens = int(token_batch.numel())

        weighted_group_tokens = group_tokens * counts
        token_weight = segment_sum(counts, group_to_token, num_tokens)
        token_mean = segment_sum(weighted_group_tokens, group_to_token, num_tokens) / token_weight.clamp_min(1.0)
        token_max = segment_max(group_tokens, group_to_token, num_tokens)
        tokens = self.repool_mlp(torch.cat((token_mean, token_max), dim=-1))
        token_positions = segment_sum(group_positions * counts, group_to_token, num_tokens) / token_weight.clamp_min(1.0)
        token_sizes = segment_sum(group_sizes * counts, group_to_token, num_tokens) / token_weight.clamp_min(1.0)
        token_stats = segment_sum(group_stats * counts, group_to_token, num_tokens) / token_weight.clamp_min(1.0)
        positional = torch.cat(
            (
                token_positions,
                token_sizes.clamp_min(1e-8).log(),
                token_weight.log1p(),
                token_stats[:, 1:3],
            ),
            dim=-1,
        )
        tokens = tokens + self.position_encoder(positional)
        tokens = self._run_transformer(tokens, token_batch)

        fine_to_token = group_to_token[inverse]
        return GlobalContextOutput(
            fine_context=tokens[fine_to_token],
            coarse_tokens=tokens,
            fine_to_token=fine_to_token,
            token_positions=token_positions,
            token_batch=token_batch,
            token_counts=token_weight,
        )


GlobalTransformer = CoarseGlobalTransformer
