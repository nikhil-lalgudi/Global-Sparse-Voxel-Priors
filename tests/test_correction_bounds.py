from types import SimpleNamespace

import pytest
import torch

from global_prior.integration.correction import (
    apply_global_correction,
    confidence_fusion,
    prepare_grid_correction,
)


def test_shared_grid_correction_is_bounded_and_resets_only_changed_moments() -> None:
    geometry = torch.zeros(3, 1, requires_grad=True)
    model = SimpleNamespace(_geo_grid_pts=geometry)
    optimizer = torch.optim.Adam([geometry], lr=0.1)
    geometry.sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    state = optimizer.state[geometry]
    assert torch.count_nonzero(state["exp_avg"]) == 3

    stats = apply_global_correction(
        model,
        grid_delta=torch.tensor([[100.0], [0.0], [-100.0]]),
        grid_gate=torch.ones(3, 1),
        step_size=0.5,
        max_delta=0.2,
        optimizer=optimizer,
        momentum_keep=0.0,
        grid_delta_is_gated=False,
    )
    # Adam's initial update is -0.1; the direct correction adds +/-0.2.
    assert torch.allclose(geometry.detach(), torch.tensor([[0.1], [-0.1], [-0.3]]), atol=1e-5)
    assert torch.all(state["exp_avg"][[0, 2]] == 0)
    assert state["exp_avg"][1].abs().item() > 0
    assert stats.delta_abs_max <= 0.2 + 1e-7
    assert stats.changed_grid_fraction == pytest.approx(2 / 3)


def test_corner_aggregation_uses_shared_indices_and_one_gate_application() -> None:
    vox_key = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [1, 8, 9, 10, 11, 12, 13, 14]])
    delta = torch.stack([torch.ones(8), torch.full((8,), 3.0)])
    gate = torch.tensor([[0.25], [0.75]])
    grid_delta, grid_gate, coverage = prepare_grid_correction(delta, gate, vox_key, 15)
    # mean([1 * .25, 3 * .75]) -- gate is applied before aggregation.
    assert torch.allclose(grid_delta[1], torch.tensor([1.25]))
    assert torch.allclose(grid_gate[1], torch.tensor([0.5]))
    assert coverage[1].item() == 2


def test_confidence_fusion_decreases_with_variance() -> None:
    learned = torch.ones(2, 1)
    ambiguity = torch.ones(2, 1)
    fused = confidence_fusion(learned, ambiguity, torch.log(torch.tensor([[0.1], [2.0]])))
    assert 0 < fused[1] < fused[0] < 1
