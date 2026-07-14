from types import SimpleNamespace

import torch

from global_prior.integration.exporter import VoxelStateExporter
from global_prior.integration.octree_codec import (
    build_grid_point_links,
    decode_octpath,
    encode_octpath,
    normalized_centers_and_sizes,
)


def _synthetic_model() -> SimpleNamespace:
    coordinates = torch.tensor(
        [[x, y, z] for x in range(2) for y in range(2) for z in range(2)],
        dtype=torch.long,
    )
    levels = torch.ones(8, 1, dtype=torch.long)
    paths = encode_octpath(coordinates, levels)
    grid_keys, vox_key = build_grid_point_links(paths, levels)
    normalized_centers, relative_sizes = normalized_centers_and_sizes(paths, levels)
    logits = torch.linspace(-1.0, 1.0, grid_keys.shape[0])[:, None]
    return SimpleNamespace(
        octpath=paths,
        octlevel=levels,
        grid_pts_key=grid_keys,
        vox_key=vox_key,
        _geo_grid_pts=logits,
        _sh0=torch.zeros(8, 3),
        _shs=torch.zeros(8, 3, 3),
        scene_center=torch.tensor([1.0, 2.0, 3.0]),
        scene_extent=torch.tensor(2.0),
        vox_center=torch.tensor([1.0, 2.0, 3.0]) + normalized_centers * 2.0,
        vox_size=relative_sizes * 2.0,
        signature=(8, grid_keys.shape[0]),
    )


def test_geosvr_octpath_round_trip_and_links() -> None:
    coordinates = torch.tensor([[0, 0, 0], [1, 0, 1], [3, 2, 1], [15, 7, 8]])
    levels = torch.tensor([1, 1, 2, 4])
    encoded = encode_octpath(coordinates, levels)
    assert torch.equal(decode_octpath(encoded, levels), coordinates)

    all_level_one = torch.tensor(
        [[x, y, z] for x in range(2) for y in range(2) for z in range(2)]
    )
    paths = encode_octpath(all_level_one, torch.ones(8, dtype=torch.long))
    grid_keys, links = build_grid_point_links(paths, torch.ones(8, dtype=torch.long))
    assert grid_keys.shape == (27, 3)
    assert links.shape == (8, 8)
    # Every shared coordinate has one and only one global index.
    assert torch.equal(grid_keys[links].reshape(-1, 3).unique(dim=0), grid_keys)


def test_exporter_builds_valid_cpu_scene() -> None:
    model = _synthetic_model()
    scene = VoxelStateExporter(coarse_level_offset=0).from_model(
        model, scene_id="synthetic", iteration=5000
    )
    assert scene.num_voxels == 8
    assert scene.num_grid_points == 27
    assert scene.edge_type is not None
    assert {0, 1}.issubset(set(scene.edge_type.tolist()))
    assert torch.allclose(scene.vox_size, torch.ones(8, 1))
    assert torch.allclose(scene.vox_center.amin(0), torch.tensor([0.5, 1.5, 2.5]))
    assert torch.allclose(scene.vox_center.amax(0), torch.tensor([1.5, 2.5, 3.5]))
    assert scene.mask_names[-2:] == ("is_surface_candidate", "is_inside_bound")
