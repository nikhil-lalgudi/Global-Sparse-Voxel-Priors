from types import SimpleNamespace

import torch

from global_prior.data.collate import make_voxel_prior_sample
from global_prior.data.corruption import GeometryCorruptionConfig, corrupt_geometry_state
from global_prior.data.dataset import VoxelSceneDataset
from global_prior.data.features import build_voxel_features
from global_prior.data.masking import (
    MaskFamily,
    MaskingConfig,
    StructuredMask,
    sample_structured_mask,
)
from global_prior.data.normalization import SceneNormalizer, fit_normalization_stats
from global_prior.graph import build_edge_attributes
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
    assert scene.edge_attr.shape[1] == 8
    assert not scene.mask_column("has_evidence_max_w").any()


def test_exporter_derives_inside_mask_and_rejects_zero_normals() -> None:
    model = _synthetic_model()
    model.inside_extent = torch.tensor(0.9)
    model._geo_grid_pts = torch.zeros_like(model._geo_grid_pts)
    scene = VoxelStateExporter(coarse_level_offset=0).from_model(
        model, scene_id="bounded", iteration=1
    )
    assert not scene.mask_column("is_inside_bound").any()
    assert not scene.mask_column("has_normal").any()


def test_evidence_rank_masks_fall_back_when_values_are_invalid() -> None:
    scene = VoxelStateExporter(coarse_level_offset=0).from_model(
        _synthetic_model(), scene_id="missing-evidence", iteration=1
    )
    mask = sample_structured_mask(
        scene,
        MaskingConfig(
            min_fraction=0.25,
            max_fraction=0.25,
            families=(MaskFamily.LOW_VISIBILITY,),
        ),
        seed=4,
    )
    assert mask.parameters["fallback"] == "random_surface"
    assert mask.num_masked > 0


def test_structured_mask_removes_density_and_normal_relation_leakage() -> None:
    scene = VoxelStateExporter(coarse_level_offset=0).from_model(
        _synthetic_model(), scene_id="masked", iteration=5000
    )
    selected = torch.ones(scene.num_voxels, dtype=torch.bool)
    mask = StructuredMask(
        family=MaskFamily.OCTREE_BRANCH,
        voxel_mask=selected,
        corner_mask=selected[:, None].expand(-1, 8).clone(),
        normal_mask=selected.clone(),
        appearance_mask=torch.zeros_like(selected),
        depth_mask=torch.zeros_like(selected),
        photometric_mask=torch.zeros_like(selected),
        neighbor_mask=selected.clone(),
        seed=0,
        parameters={},
    )
    sample = make_voxel_prior_sample(scene, structured_mask=mask)
    assert torch.count_nonzero(sample.scene.edge_attr[:, 6:8]) == 0


def test_geometry_corruption_recomputes_relation_attributes() -> None:
    scene = VoxelStateExporter(coarse_level_offset=0).from_model(
        _synthetic_model(), scene_id="corrupted", iteration=5000
    )
    corrupted = corrupt_geometry_state(
        scene,
        GeometryCorruptionConfig(
            density_noise=True,
            normal_perturbation=False,
            drop_local_neighbors=False,
            coarsen_branches=False,
            remove_appearance=False,
            perturb_depth_disagreement=False,
            incomplete_subdivision=False,
            density_noise_std=0.2,
        ),
        seed=9,
    )
    expected = build_edge_attributes(
        corrupted.edge_index,
        corrupted.vox_center,
        corrupted.vox_size,
        corrupted.octlevel,
        normals=corrupted.voxel_normals,
        corner_logits=corrupted.geo_grid_logits[:, 0][corrupted.vox_key],
    )
    assert torch.allclose(corrupted.edge_attr, expected)
    assert not torch.allclose(corrupted.edge_attr[:, 7], scene.edge_attr[:, 7])


def test_geometry_corruption_preserves_legacy_relation_width() -> None:
    scene = VoxelStateExporter(coarse_level_offset=0).from_model(
        _synthetic_model(), scene_id="legacy", iteration=1
    )
    legacy = scene.replace(
        edge_attr=torch.cat((scene.edge_attr[:, :5], scene.edge_attr[:, 6:]), dim=-1)
    )
    corrupted = corrupt_geometry_state(
        legacy,
        GeometryCorruptionConfig(
            density_noise=True,
            normal_perturbation=False,
            drop_local_neighbors=False,
            coarsen_branches=False,
            remove_appearance=False,
            perturb_depth_disagreement=False,
            incomplete_subdivision=False,
        ),
        seed=2,
    )
    assert corrupted.edge_attr.shape[1] == 7


def test_fixed_augmentation_mode_keeps_the_overfit_mask_across_epochs() -> None:
    scene = VoxelStateExporter(coarse_level_offset=0).from_model(
        _synthetic_model(), scene_id="fixed-mask", iteration=1
    )
    config = MaskingConfig(
        min_fraction=0.5,
        max_fraction=0.5,
        families=(MaskFamily.RANDOM_SURFACE,),
    )
    dataset = VoxelSceneDataset(
        [scene], masking_config=config, seed=19, fixed_augmentations=True
    )
    first = dataset[0].structured_mask
    dataset.set_epoch(11)
    second = dataset[0].structured_mask
    assert first is not None and second is not None
    assert first.seed == second.seed
    assert torch.equal(first.voxel_mask, second.voxel_mask)


def test_feature_builder_applies_fitted_log_size_normalization() -> None:
    scene = VoxelStateExporter(coarse_level_offset=0).from_model(
        _synthetic_model(), scene_id="normalized-size", iteration=1
    )
    stats = fit_normalization_stats([scene])
    normalized = SceneNormalizer(stats)(scene)
    bundle = build_voxel_features(normalized)
    size_column = bundle.names.index("pos.log_voxel_size")
    assert torch.allclose(
        bundle.features[:, size_column],
        torch.zeros(scene.num_voxels),
        atol=1e-5,
    )
