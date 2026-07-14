from __future__ import annotations

from types import SimpleNamespace

import torch

from global_prior.losses import (
    ComposedPriorLoss,
    aggregate_corner_predictions,
    appearance_invariance_loss,
    correction_necessity_target,
    correction_regularization_loss,
    grid_prediction_from_voxels,
    heteroscedastic_uncertainty_loss,
    normal_cosine_loss,
    shared_grid_density_loss,
    surface_importance_weights,
)
from global_prior.models import VoxelPriorOutput, predictive_confidence


def test_shared_corner_aggregation_and_effective_gate() -> None:
    delta = torch.tensor([[1.0] * 8, [3.0] * 8])
    keys = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]])
    grid_delta, grid_weight = aggregate_corner_predictions(
        delta, torch.tensor([[1.0], [3.0]]), keys, 8
    )
    assert torch.allclose(grid_delta, torch.full((8, 1), 2.5))
    assert torch.allclose(grid_weight, torch.full((8, 1), 4.0))

    output = VoxelPriorOutput(
        voxel_corner_delta=delta,
        voxel_gate=torch.ones(2, 1),
        log_variance=torch.zeros(2, 1),
        auxiliary_normal=None,
        latent=torch.zeros(2, 4),
        fused_gate=torch.zeros(2, 1),
    )
    batch = SimpleNamespace(
        vox_key=keys,
        input_grid_logits=torch.arange(8, dtype=torch.float32).unsqueeze(-1),
    )
    prediction, effective_delta, _ = grid_prediction_from_voxels(output, batch)
    assert torch.equal(prediction, batch.input_grid_logits)
    assert torch.equal(effective_delta, torch.zeros_like(effective_delta))


def test_individual_losses_have_expected_optima_and_weighting() -> None:
    prediction = torch.tensor([[0.0], [1.0]])
    assert shared_grid_density_loss(prediction, prediction) == 0
    weights = surface_importance_weights(signed_distance=torch.tensor([[0.0], [1.0]]), tau=0.2)
    assert weights[0] == 1 and weights[1] < 0.01

    normals = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert torch.allclose(normal_cosine_loss(normals, normals), torch.tensor(0.0))
    assert normal_cosine_loss(normals, -normals) > 1.9

    correction = torch.ones(2, 8)
    reliable = correction_regularization_loss(correction, torch.zeros(2, 1))
    ambiguous = correction_regularization_loss(correction, torch.ones(2, 1))
    assert reliable == 1 and ambiguous == 0

    target = correction_necessity_target(torch.zeros(2, 8), torch.tensor([[0.0] * 8, [1.0] * 8]), tau=0.5)
    assert torch.equal(target, torch.tensor([[0.0], [1.0]]))

    assert appearance_invariance_loss(
        torch.zeros(2, 8), torch.zeros(2, 8), torch.ones(2, 1), torch.ones(2, 1)
    ) == 0


def test_uncertainty_and_confidence_are_finite_at_extreme_values() -> None:
    log_variance = torch.tensor([[-1e30], [0.0], [1e30], [float("nan")]])
    error = torch.tensor([[1e20], [0.0], [1.0], [2.0]])
    loss = heteroscedastic_uncertainty_loss(log_variance, error)
    confidence = predictive_confidence(log_variance)
    assert torch.isfinite(loss)
    assert torch.isfinite(confidence).all()
    assert torch.all((confidence >= 0) & (confidence <= 1))


def test_composed_loss_is_finite_and_differentiable() -> None:
    generator = torch.Generator().manual_seed(33)
    n, k = 5, 12
    vox_key = torch.randint(0, k, (n, 8), generator=generator)
    input_grid = torch.randn(k, 1, generator=generator)
    target_grid = input_grid + 0.2 * torch.randn(k, 1, generator=generator)
    delta = (0.1 * torch.randn(n, 8, generator=generator)).requires_grad_()
    gate_logits = torch.randn(n, 1, generator=generator, requires_grad=True)
    log_variance = torch.randn(n, 1, generator=generator, requires_grad=True)
    output = VoxelPriorOutput(
        voxel_corner_delta=delta,
        voxel_gate=gate_logits.sigmoid(),
        log_variance=log_variance,
        auxiliary_normal=None,
        latent=torch.randn(n, 8, generator=generator),
        fused_gate=gate_logits.sigmoid(),
        local_ambiguity=torch.rand(n, 1, generator=generator),
    )
    paired = VoxelPriorOutput(
        voxel_corner_delta=delta + 0.01,
        voxel_gate=(gate_logits + 0.01).sigmoid(),
        log_variance=log_variance,
        auxiliary_normal=None,
        latent=output.latent,
    )
    batch = SimpleNamespace(
        input_grid_logits=input_grid,
        target_grid_logits=target_grid,
        vox_key=vox_key,
        target_grid_mask=torch.ones(k, 1, dtype=torch.bool),
        masks={"invariance": torch.ones(n, 1, dtype=torch.bool)},
    )
    components = ComposedPriorLoss()(output, batch, paired_output=paired)
    assert set(("total", "grid", "normal", "correction", "gate", "uncertainty", "invariance")) <= components.keys()
    assert all(torch.isfinite(value) for value in components.values())
    components["total"].backward()
    assert delta.grad is not None and torch.isfinite(delta.grad).all()
    assert gate_logits.grad is not None and torch.isfinite(gate_logits.grad).all()
    assert log_variance.grad is not None and torch.isfinite(log_variance.grad).all()
