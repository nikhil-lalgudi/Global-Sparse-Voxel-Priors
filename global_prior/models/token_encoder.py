"""Voxel token encoder for adaptive sparse-octree reconstruction state."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from ._utils import as_column, get_field, get_mask


class TokenEncoder(nn.Module):
    """Encode raw voxel state and its structural/positional metadata.

    ``voxel_features`` is expected to already contain the geometry, appearance,
    structure, and evidence values selected by the exporter. Position, size,
    level, and the six required validity flags are encoded on separate paths so
    that missing-value zeroes cannot be confused with valid measurements.
    """

    validity_names = (
        "has_normal",
        "has_depth_prior",
        "has_multiview",
        "has_visibility",
        "is_surface_candidate",
        "is_inside_bound",
    )

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        *,
        max_levels: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if max_levels <= 0:
            raise ValueError("max_levels must be positive")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.max_levels = max_levels
        self.feature_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # normalized xyz, log(size), and radius from scene center
        self.position_encoder = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.level_embedding = nn.Embedding(max_levels, hidden_dim)
        self.validity_encoder = nn.Sequential(
            nn.Linear(len(self.validity_names), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        batch_or_features: Any,
        voxel_positions: Tensor | None = None,
        voxel_levels: Tensor | None = None,
        voxel_sizes: Tensor | None = None,
        masks: dict[str, Tensor] | None = None,
    ) -> Tensor:
        if isinstance(batch_or_features, Tensor):
            features = batch_or_features
            batch: Any = {"masks": masks or {}}
        else:
            batch = batch_or_features
            features = get_field(batch, "voxel_features")
            voxel_positions = get_field(batch, "voxel_positions") if voxel_positions is None else voxel_positions
            voxel_levels = get_field(batch, "voxel_levels") if voxel_levels is None else voxel_levels
            voxel_sizes = get_field(batch, "voxel_sizes") if voxel_sizes is None else voxel_sizes

        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(
                f"voxel_features must have shape [N, {self.input_dim}], got {tuple(features.shape)}"
            )
        n = features.shape[0]
        if voxel_positions is None:
            voxel_positions = features.new_zeros(n, 3)
        if voxel_levels is None:
            voxel_levels = torch.zeros(n, device=features.device, dtype=torch.long)
        if voxel_sizes is None:
            voxel_sizes = features.new_ones(n, 1)
        if voxel_positions.shape != (n, 3):
            raise ValueError(f"voxel_positions must have shape [N, 3], got {tuple(voxel_positions.shape)}")

        sizes = as_column(voxel_sizes, name="voxel_sizes").to(dtype=features.dtype)
        levels = as_column(voxel_levels, name="voxel_levels")[:, 0].long()
        levels = levels.clamp(0, self.max_levels - 1)
        radius = voxel_positions.norm(dim=-1, keepdim=True)
        position_features = torch.cat(
            (voxel_positions.to(features.dtype), sizes.clamp_min(1e-8).log(), radius.to(features.dtype)),
            dim=-1,
        )

        if isinstance(batch_or_features, Tensor):
            validity = []
            supplied_masks = masks or {}
            for name in self.validity_names:
                value = supplied_masks.get(name)
                if value is None:
                    validity.append(features.new_zeros(n, 1))
                else:
                    validity.append(as_column(value.to(features), name=name))
        else:
            validity = [get_mask(batch, name, features) for name in self.validity_names]
        validity_features = torch.cat(validity, dim=-1)

        encoded = (
            self.feature_encoder(features)
            + self.position_encoder(position_features)
            + self.level_embedding(levels)
            + self.validity_encoder(validity_features)
        )
        return self.output_norm(encoded + self.output(encoded))


# More explicit alias used by a few experiment configs.
VoxelTokenEncoder = TokenEncoder
