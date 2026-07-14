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
