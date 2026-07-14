import torch

from global_prior.graph.octree_graph import SPATIAL_EDGE, build_octree_graph
from global_prior.graph.parent_map import encode_octpath


def _edge_semantics(graph, new_to_old: torch.Tensor | None = None) -> set[tuple[int, int, int]]:
    if new_to_old is None:
        new_to_old = torch.arange(graph.num_nodes)
    return {
        (int(new_to_old[source]), int(new_to_old[target]), int(kind))
        for (source, target), kind in zip(graph.edge_index.T.tolist(), graph.edge_type.tolist(), strict=True)
    }


def test_graph_is_equivariant_to_voxel_permutation() -> None:
    # One active parent and four level-2 children in a face-connected square.
    coordinates = [(0, 0, 0), (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    levels = torch.tensor([1, 2, 2, 2, 2])
    paths = torch.tensor(
        [encode_octpath(*coordinate, int(level)) for coordinate, level in zip(coordinates, levels, strict=True)]
    )
    centers = torch.tensor(
        [[-0.25, -0.25, -0.25], [-0.375, -0.375, -0.375], [-0.125, -0.375, -0.375],
         [-0.375, -0.125, -0.375], [-0.125, -0.125, -0.375]],
        dtype=torch.float32,
    )
    sizes = torch.tensor([[0.5], [0.25], [0.25], [0.25], [0.25]])
    graph = build_octree_graph(paths, levels, centers, sizes, coarse_level=1, knn_k=1)
    permutation = torch.tensor([3, 0, 4, 1, 2])
    permuted = build_octree_graph(
        paths[permutation], levels[permutation], centers[permutation], sizes[permutation],
        coarse_level=1, knn_k=1,
    )
    assert _edge_semantics(graph) == _edge_semantics(permuted, permutation)

    restored_parent = torch.full_like(permuted.parent_index, -1)
    for new_index, old_index in enumerate(permutation.tolist()):
        parent = int(permuted.parent_index[new_index])
        restored_parent[old_index] = -1 if parent < 0 else int(permutation[parent])
    assert torch.equal(restored_parent, graph.parent_index)
    spatial = graph.edge_index[:, graph.edge_type == SPATIAL_EDGE]
    assert spatial.shape[1] == 8  # four undirected square sides, stored both ways


def test_graph_translation_does_not_change_relative_attributes() -> None:
    paths = torch.tensor([encode_octpath(0, 0, 0, 2), encode_octpath(1, 0, 0, 2)])
    levels = torch.tensor([2, 2])
    centers = torch.tensor([[0.0, 0, 0], [0.25, 0, 0]])
    sizes = torch.full((2, 1), 0.25)
    first = build_octree_graph(paths, levels, centers, sizes, coarse_level=1)
    second = build_octree_graph(paths, levels, centers + 100, sizes, coarse_level=1)
    assert torch.equal(first.edge_index, second.edge_index)
    assert torch.equal(first.edge_type, second.edge_type)
    assert torch.allclose(first.edge_attr, second.edge_attr)
