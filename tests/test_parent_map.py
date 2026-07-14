import torch

from global_prior.graph.parent_map import (
    build_coarse_map,
    build_parent_index,
    build_virtual_hierarchy,
    decode_octpath,
    encode_octpath,
    truncate_octpath,
)


def test_geosvr_left_aligned_codec_and_active_parents() -> None:
    identities = [
        (encode_octpath(0, 0, 0, 1), 1),
        (encode_octpath(0, 0, 0, 2), 2),
        (encode_octpath(1, 0, 0, 2), 2),
        (encode_octpath(3, 2, 1, 3), 3),
    ]
    paths = torch.tensor([item[0] for item in identities])
    levels = torch.tensor([item[1] for item in identities])
    assert decode_octpath(int(paths[-1]), 3) == (3, 2, 1)
    assert int(paths[1]) != 0 or int(paths[2]) != 1  # not compact/right-aligned IDs
    assert truncate_octpath(int(paths[2]), 2, 1) == int(paths[0])
    assert build_parent_index(paths, levels).tolist() == [-1, 0, 0, -1]


def test_coarse_group_ids_are_canonical_under_permutation() -> None:
    coordinates = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
    paths = torch.tensor([encode_octpath(*xyz, 3) for xyz in coordinates])
    levels = torch.full((4,), 3)
    baseline = build_coarse_map(paths, levels, coarse_level=2)
    permutation = torch.tensor([2, 0, 3, 1])
    permuted = build_coarse_map(paths[permutation], levels[permutation], coarse_level=2)
    restored = torch.empty_like(permuted.index)
    restored[permutation] = permuted.index
    assert torch.equal(restored, baseline.index)
    assert baseline.counts.tolist() == [2, 2]


def test_virtual_hierarchy_fills_missing_parent() -> None:
    paths = torch.tensor([encode_octpath(5, 2, 1, 3)])
    levels = torch.tensor([3])
    hierarchy = build_virtual_hierarchy(paths, levels, minimum_level=1)
    assert hierarchy.paths.numel() == 3
    assert hierarchy.is_virtual.sum().item() == 2
    fine_node = int(hierarchy.fine_to_hierarchy[0])
    parent = int(hierarchy.parent_index[fine_node])
    assert parent >= 0
    assert int(hierarchy.levels[parent]) == 2
