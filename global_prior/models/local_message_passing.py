"""Typed local graph updates implemented with stock PyTorch scatter operations."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from ._utils import as_column, canonical_edge_index, get_field, segment_sum


class TypedLocalMessagePassing(nn.Module):
    """A residual edge-type-aware message-passing block.

    Edges are interpreted as ``source -> destination``. The block uses mean
    aggregation so its scale does not change with graph degree and is equivariant
    to both voxel and edge ordering.
    """

    relative_dim = 7  # xyz offset, level difference, log size ratio, normal cosine, density difference

    def __init__(
        self,
        hidden_dim: int = 128,
        *,
        num_edge_types: int = 8,
        edge_type_dim: int = 16,
        edge_attr_dim: int = 0,
        expansion: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_edge_types <= 0:
            raise ValueError("hidden_dim and num_edge_types must be positive")
        if edge_attr_dim < 0:
            raise ValueError("edge_attr_dim cannot be negative")
        inner = max(hidden_dim, expansion * hidden_dim)
        relation_dim = max(16, hidden_dim // 4)
        self.hidden_dim = hidden_dim
        self.num_edge_types = num_edge_types
        self.edge_attr_dim = edge_attr_dim
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.edge_type_embedding = nn.Embedding(num_edge_types, edge_type_dim)
        self.relative_encoder = nn.Sequential(
            nn.Linear(self.relative_dim, relation_dim),
            nn.SiLU(),
            nn.Linear(relation_dim, relation_dim),
        )
        self.edge_attr_encoder = (
            nn.Sequential(nn.Linear(edge_attr_dim, relation_dim), nn.SiLU()) if edge_attr_dim else None
        )
        message_dim = 2 * hidden_dim + edge_type_dim + relation_dim
        if self.edge_attr_encoder is not None:
            message_dim += relation_dim
        self.message_mlp = nn.Sequential(
            nn.Linear(message_dim, inner),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(inner, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, inner),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(inner, hidden_dim),
        )
        self.update_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, expansion * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def relative_features(
        edge_index: Tensor,
        positions: Tensor | None,
        levels: Tensor | None,
        sizes: Tensor | None,
        normals: Tensor | None,
        density: Tensor | None,
        *,
        reference: Tensor,
    ) -> Tensor:
        source, destination = edge_index
        e = source.numel()
        dtype = reference.dtype
        device = reference.device

        if positions is None:
            offset = torch.zeros(e, 3, device=device, dtype=dtype)
        else:
            positions = positions.to(device=device, dtype=dtype)
            offset = positions[source] - positions[destination]
            if sizes is not None:
                size_values = as_column(sizes, name="voxel_sizes")[:, 0].to(device=device, dtype=dtype)
                scale = (size_values[source] * size_values[destination]).clamp_min(1e-12).sqrt()
                offset = offset / scale.unsqueeze(-1)

        if levels is None:
            level_difference = torch.zeros(e, 1, device=device, dtype=dtype)
        else:
            level_values = as_column(levels, name="voxel_levels")[:, 0].to(device=device, dtype=dtype)
            level_difference = (level_values[source] - level_values[destination]).unsqueeze(-1)

        if sizes is None:
            size_ratio = torch.zeros(e, 1, device=device, dtype=dtype)
        else:
            size_values = as_column(sizes, name="voxel_sizes")[:, 0].to(device=device, dtype=dtype)
            size_ratio = (
                size_values[source].clamp_min(1e-8).log()
                - size_values[destination].clamp_min(1e-8).log()
            ).unsqueeze(-1)

        if normals is None:
            normal_cosine = torch.zeros(e, 1, device=device, dtype=dtype)
        else:
            normals = normals.to(device=device, dtype=dtype)
            normalized = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            normal_cosine = (normalized[source] * normalized[destination]).sum(-1, keepdim=True)

        if density is None:
            density_difference = torch.zeros(e, 1, device=device, dtype=dtype)
        else:
            density_values = as_column(density, name="voxel_density")[:, 0].to(device=device, dtype=dtype)
            density_difference = (density_values[source] - density_values[destination]).unsqueeze(-1)

        # Bounding extreme/corrupted metadata prevents a single edge from
        # destabilizing all messages without changing ordinary values.
        return torch.cat(
            (offset, level_difference, size_ratio, normal_cosine, density_difference), dim=-1
        ).clamp(-20.0, 20.0)

    def forward(
        self,
        hidden: Tensor,
        edge_index: Tensor,
        edge_type: Tensor | None = None,
        *,
        positions: Tensor | None = None,
        levels: Tensor | None = None,
        sizes: Tensor | None = None,
        normals: Tensor | None = None,
        density: Tensor | None = None,
        edge_attr: Tensor | None = None,
    ) -> Tensor:
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden_dim:
            raise ValueError(f"hidden must have shape [N, {self.hidden_dim}], got {tuple(hidden.shape)}")
        edges = canonical_edge_index(edge_index).to(hidden.device)
        source, destination = edges
        n, e = hidden.shape[0], source.numel()
        if e and ((edges < 0).any() or (edges >= n).any()):
            raise IndexError("edge_index contains a voxel index outside [0, N)")

        if edge_type is None:
            edge_type = torch.zeros(e, device=hidden.device, dtype=torch.long)
        else:
            edge_type = edge_type.reshape(-1).to(device=hidden.device, dtype=torch.long)
        if edge_type.numel() != e:
            raise ValueError("edge_type must contain one value per edge")
        if e and ((edge_type < 0).any() or (edge_type >= self.num_edge_types).any()):
            raise ValueError(f"edge_type values must lie in [0, {self.num_edge_types})")

        normalized = self.input_norm(hidden)
        if e:
            relative = self.relative_features(
                edges, positions, levels, sizes, normals, density, reference=hidden
            )
            parts = (
                normalized[source],
                normalized[destination],
                self.relative_encoder(relative),
                self.edge_type_embedding(edge_type),
            )
            message_parts = list(parts)
            if self.edge_attr_encoder is not None:
                if edge_attr is None:
                    edge_attr = hidden.new_zeros(e, self.edge_attr_dim)
                if edge_attr.shape != (e, self.edge_attr_dim):
                    raise ValueError(
                        f"edge_attr must have shape [{e}, {self.edge_attr_dim}], got {tuple(edge_attr.shape)}"
                    )
                message_parts.append(self.edge_attr_encoder(edge_attr.to(hidden)))
            messages = self.message_mlp(torch.cat(message_parts, dim=-1))
            aggregate = segment_sum(messages, destination, n)
            degree = segment_sum(hidden.new_ones(e, 1), destination, n)
            aggregate = aggregate / degree.clamp_min(1.0)
        else:
            aggregate = hidden.new_zeros(n, self.hidden_dim)

        updated = self.update_norm(hidden + self.update_mlp(torch.cat((normalized, aggregate), dim=-1)))
        return self.output_norm(updated + self.ffn(updated))


class LocalMessagePassingStack(nn.Module):
    """Convenience wrapper around several independent local blocks."""

    def __init__(self, num_blocks: int, **block_kwargs: Any) -> None:
        super().__init__()
        if num_blocks < 0:
            raise ValueError("num_blocks cannot be negative")
        self.blocks = nn.ModuleList(TypedLocalMessagePassing(**block_kwargs) for _ in range(num_blocks))

    def forward(self, hidden: Tensor, batch: Any) -> Tensor:
        edge_index = get_field(batch, "edge_index", hidden.new_empty((2, 0), dtype=torch.long))
        edge_type = get_field(batch, "edge_type", None)
        normals = get_field(batch, "voxel_normals", get_field(batch, "normals", None))
        density = get_field(batch, "voxel_density", get_field(batch, "center_density", None))
        feature_names = tuple(get_field(batch, "feature_names", ()) or ())
        features = get_field(batch, "voxel_features", None)
        if features is not None and feature_names:
            if normals is None and all(f"geom.normal_{axis}" in feature_names for axis in "xyz"):
                normal_columns = [feature_names.index(f"geom.normal_{axis}") for axis in "xyz"]
                normals = features[:, normal_columns]
            if density is None and "geom.center_density" in feature_names:
                density_index = feature_names.index("geom.center_density")
                density = features[:, density_index : density_index + 1]
        kwargs = {
            "positions": get_field(batch, "voxel_positions", None),
            "levels": get_field(batch, "voxel_levels", None),
            "sizes": get_field(batch, "voxel_sizes", None),
            "normals": normals,
            "density": density,
            "edge_attr": get_field(batch, "edge_attr", None),
        }
        for block in self.blocks:
            hidden = block(hidden, edge_index, edge_type, **kwargs)
        return hidden


# Backwards-friendly shorter name.
LocalMessagePassingBlock = TypedLocalMessagePassing
