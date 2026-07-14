from __future__ import annotations

from types import SimpleNamespace

import torch

from global_prior.models import (
    GlobalSparseVoxelPrior,
    LocalBaseline,
    PerTokenMLPBaseline,
    TypedLocalMessagePassing,
)


def _batch(n: int = 14, feature_dim: int = 12, num_grid: int = 25) -> SimpleNamespace:
    generator = torch.Generator().manual_seed(17)
    source = torch.arange(n).repeat_interleave(2)
    destination = torch.stack(((torch.arange(n) + 1) % n, (torch.arange(n) - 1) % n), dim=1).reshape(-1)
    return SimpleNamespace(
        voxel_features=torch.randn(n, feature_dim, generator=generator),
        voxel_positions=torch.randn(n, 3, generator=generator),
        voxel_levels=torch.randint(0, 5, (n, 1), generator=generator),
        voxel_sizes=torch.rand(n, 1, generator=generator) + 0.1,
        edge_index=torch.stack((source, destination)),
        edge_type=torch.arange(source.numel()) % 4,
        edge_attr=torch.randn(source.numel(), 2, generator=generator),
        parent_index=torch.full((n,), -1, dtype=torch.long),
        coarse_index=torch.arange(n) // 2,
        batch_index=torch.cat((torch.zeros(n // 2), torch.ones(n - n // 2))).long(),
        vox_key=torch.randint(0, num_grid, (n, 8), generator=generator),
        input_grid_logits=torch.randn(num_grid, 1, generator=generator),
        target_grid_logits=torch.randn(num_grid, 1, generator=generator),
        masks={
            "has_normal": torch.ones(n, 1, dtype=torch.bool),
            "has_depth_prior": torch.ones(n, 1, dtype=torch.bool),
            "has_multiview": torch.ones(n, 1, dtype=torch.bool),
            "has_visibility": torch.ones(n, 1, dtype=torch.bool),
            "is_surface_candidate": (torch.arange(n) % 2 == 0).unsqueeze(-1),
            "is_inside_bound": torch.ones(n, 1, dtype=torch.bool),
        },
        voxel_normals=torch.randn(n, 3, generator=generator),
        local_ambiguity=torch.linspace(0.05, 0.95, n).unsqueeze(-1),
    )


def _permute_batch(batch: SimpleNamespace, permutation: torch.Tensor) -> tuple[SimpleNamespace, torch.Tensor]:
    n = permutation.numel()
    old_to_new = torch.empty_like(permutation)
    old_to_new[permutation] = torch.arange(n)
    per_voxel = {
        "voxel_features",
        "voxel_positions",
        "voxel_levels",
        "voxel_sizes",
        "parent_index",
        "coarse_index",
        "batch_index",
        "vox_key",
        "voxel_normals",
        "local_ambiguity",
    }
    values = vars(batch).copy()
    for name in per_voxel:
        values[name] = values[name][permutation]
    values["edge_index"] = old_to_new[values["edge_index"]]
    values["masks"] = {name: value[permutation] for name, value in values["masks"].items()}
    return SimpleNamespace(**values), old_to_new


def test_hierarchical_prior_shapes_bounds_and_global_cap() -> None:
    batch = _batch()
    model = GlobalSparseVoxelPrior(
        12,
        hidden_dim=32,
        num_attention_heads=4,
        num_global_layers=2,
        edge_attr_dim=2,
        max_global_tokens=2,
        delta_max=0.4,
        predict_normals=True,
    ).eval()
    output = model(batch)

    assert output.voxel_corner_delta.shape == (14, 8)
    assert output.voxel_gate.shape == output.log_variance.shape == (14, 1)
    assert output.auxiliary_normal is not None and output.auxiliary_normal.shape == (14, 3)
    assert output.latent.shape == (14, 32)
    assert output.coarse_latent is not None and output.coarse_latent.shape[0] <= 4  # two scenes x cap two
    assert output.fine_to_coarse_token is not None
    assert output.fine_to_coarse_token.shape == (14,)
    assert output.fine_to_coarse_token.max() < output.coarse_latent.shape[0]
    assert torch.all(output.voxel_corner_delta.abs() <= 0.4 + 1e-6)
    assert torch.all((output.voxel_gate >= 0) & (output.voxel_gate <= 1))
    assert torch.all((output.fused_gate >= 0) & (output.fused_gate <= 1))
    assert torch.allclose(output.auxiliary_normal.norm(dim=-1), torch.ones(14), atol=1e-5)
    assert all(torch.isfinite(value).all() for value in (
        output.voxel_corner_delta,
        output.voxel_gate,
        output.log_variance,
        output.latent,
    ))


def test_full_prior_is_voxel_permutation_equivariant() -> None:
    batch = _batch(n=12)
    model = GlobalSparseVoxelPrior(
        12,
        hidden_dim=24,
        num_attention_heads=4,
        num_global_layers=1,
        num_pre_local_blocks=1,
        num_post_local_blocks=1,
        edge_attr_dim=2,
        max_global_tokens=8,
        dropout=0.0,
    ).eval()
    permutation = torch.randperm(12, generator=torch.Generator().manual_seed(91))
    permuted, old_to_new = _permute_batch(batch, permutation)

    with torch.no_grad():
        original = model(batch)
        changed = model(permuted)
    assert torch.allclose(original.voxel_corner_delta, changed.voxel_corner_delta[old_to_new], atol=2e-5)
    assert torch.allclose(original.voxel_gate, changed.voxel_gate[old_to_new], atol=2e-5)
    assert torch.allclose(original.latent, changed.latent[old_to_new], atol=2e-5)


def test_typed_local_block_is_edge_order_invariant() -> None:
    generator = torch.Generator().manual_seed(5)
    hidden = torch.randn(9, 16, generator=generator)
    edge_index = torch.randint(0, 9, (2, 30), generator=generator)
    edge_type = torch.randint(0, 4, (30,), generator=generator)
    edge_order = torch.randperm(30, generator=generator)
    block = TypedLocalMessagePassing(16, num_edge_types=4).eval()

    first = block(hidden, edge_index, edge_type)
    second = block(hidden, edge_index[:, edge_order], edge_type[edge_order])
    assert torch.allclose(first, second, atol=2e-6)


def test_local_and_per_token_baselines_follow_output_contract() -> None:
    batch = _batch(n=8)
    local = LocalBaseline(
        12, hidden_dim=16, num_local_blocks=2, num_capacity_blocks=1, edge_attr_dim=2
    )
    independent = PerTokenMLPBaseline(12, hidden_dim=16, num_blocks=2)
    for output in (local(batch), independent(batch)):
        assert output.voxel_corner_delta.shape == (8, 8)
        assert output.voxel_gate.shape == output.log_variance.shape == (8, 1)
        assert output.latent.shape == (8, 16)
        assert output.coarse_latent is None


def test_default_local_baseline_is_parameter_matched() -> None:
    global_model = GlobalSparseVoxelPrior(24)
    local_model = LocalBaseline(24)
    global_count = sum(parameter.numel() for parameter in global_model.parameters())
    local_count = sum(parameter.numel() for parameter in local_model.parameters())
    assert abs(global_count - local_count) / global_count < 0.02
