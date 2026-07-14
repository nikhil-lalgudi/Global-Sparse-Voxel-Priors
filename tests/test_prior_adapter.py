from types import SimpleNamespace

import torch
from torch import nn

from global_prior.checkpoint import LoadedPrior
from global_prior.integration.adapter import GeoSVRPriorAdapter
from global_prior.integration.octree_codec import (
    build_grid_point_links,
    encode_octpath,
    normalized_centers_and_sizes,
)
from global_prior.models.outputs import VoxelPriorOutput


class ConstantPrior(nn.Module):
    def forward(self, batch):
        n = batch.voxel_features.shape[0]
        reference = batch.voxel_features
        return VoxelPriorOutput(
            voxel_corner_delta=torch.ones(n, 8, device=reference.device),
            voxel_gate=torch.full((n, 1), 0.75, device=reference.device),
            log_variance=torch.full((n, 1), -2.0, device=reference.device),
            auxiliary_normal=None,
            latent=torch.zeros(n, 4, device=reference.device),
            fused_gate=torch.full((n, 1), 0.5, device=reference.device),
        )


def _model():
    coords = torch.tensor([[x, y, z] for x in range(2) for y in range(2) for z in range(2)])
    levels = torch.ones(8, 1, dtype=torch.long)
    paths = encode_octpath(coords, levels)
    keys, links = build_grid_point_links(paths, levels)
    centers, sizes = normalized_centers_and_sizes(paths, levels)
    return SimpleNamespace(
        octpath=paths,
        octlevel=levels,
        grid_pts_key=keys,
        vox_key=links,
        _geo_grid_pts=torch.zeros(keys.shape[0], 1, requires_grad=True),
        _sh0=torch.zeros(8, 3),
        _shs=torch.zeros(8, 3, 3),
        scene_center=torch.zeros(3),
        scene_extent=torch.tensor(2.0),
        vox_center=centers * 2,
        vox_size=sizes * 2,
        signature=(8, keys.shape[0]),
    )


def test_adapter_applies_fused_gate_once_before_grid_aggregation() -> None:
    loaded = LoadedPrior(
        model=ConstantPrior(),
        normalizer=None,
        feature_names=(),
        evidence_names=(),
        mask_names=(),
        payload={"model": {}, "schema": {}},
    )
    adapter = GeoSVRPriorAdapter(
        loaded,
        {
            "enabled": True,
            "mode": "correction",
            "start_iter": 1,
            "end_iter": 10,
            "interval": 1,
            "step_size": 0.1,
            "max_grid_delta": 1.0,
            "momentum_keep": 0.0,
            "coarse_level_offset": 0,
        },
        device="cpu",
    )
    model = _model()
    stats = adapter.maybe_apply(model, scene_id="synthetic", iteration=1)
    assert stats is not None
    # raw delta 1 * fused gate .5, then one .1 correction step.
    assert torch.allclose(model._geo_grid_pts, torch.full_like(model._geo_grid_pts, 0.05))
    assert stats.gate_mean == 0.5
