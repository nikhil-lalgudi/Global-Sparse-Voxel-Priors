from types import SimpleNamespace

import torch

from global_prior.baselines import NoPriorBaseline, ParentAveragingBaseline


def test_parent_average_uses_active_parent_and_respects_training_mask() -> None:
    batch = SimpleNamespace(
        input_grid_logits=torch.tensor([[0.0], [2.0], [4.0]]),
        vox_key=torch.tensor([[0] * 8, [1] * 8, [2] * 8]),
        parent_index=torch.tensor([-1, 0, -1]),
        edge_index=torch.tensor([[0, 2], [2, 0]]),
        edge_type=torch.tensor([1, 1]),
        masks={"training_mask": torch.tensor([False, True, True])},
    )
    output = ParentAveragingBaseline()(batch)
    assert torch.all(output.voxel_corner_delta[1] == -2)
    assert torch.all(output.voxel_corner_delta[2] == -4)
    assert output.fused_gate[:, 0].tolist() == [0.0, 1.0, 1.0]


def test_no_prior_is_identity() -> None:
    batch = SimpleNamespace(
        input_grid_logits=torch.arange(4.0)[:, None],
        vox_key=torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]]),
    )
    output = NoPriorBaseline()(batch)
    assert torch.count_nonzero(output.voxel_corner_delta) == 0
    assert torch.count_nonzero(output.voxel_gate) == 0


def test_parent_average_preserves_corner_structure_and_requires_a_mask() -> None:
    parent_corners = torch.arange(8.0)
    child_corners = torch.arange(8.0) + 10.0
    logits = torch.cat((parent_corners, child_corners))[:, None]
    batch = SimpleNamespace(
        input_grid_logits=logits,
        vox_key=torch.tensor([list(range(8)), list(range(8, 16))]),
        parent_index=torch.tensor([-1, 0]),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        edge_type=torch.empty(0, dtype=torch.long),
        masks={},
    )
    output = ParentAveragingBaseline()(batch)
    assert torch.equal(output.voxel_corner_delta[1], torch.full((8,), -10.0))
    assert torch.count_nonzero(output.fused_gate) == 0
