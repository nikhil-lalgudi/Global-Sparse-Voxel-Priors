import pytest
import torch

from global_prior.graph.aggregation import aggregate_corner_predictions


def test_shared_corner_predictions_are_weighted_once_per_grid_point() -> None:
    delta = torch.tensor(
        [[1.0, 2, 3, 4, 5, 6, 7, 8], [10.0, 20, 30, 40, 50, 60, 70, 80]],
        requires_grad=True,
    )
    keys = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7], [0, 8, 9, 10, 11, 12, 13, 14]]
    )
    weights = torch.tensor([[1.0], [3.0]])
    grid_delta, grid_weight = aggregate_corner_predictions(delta, weights, keys, 16)
    assert grid_delta.shape == grid_weight.shape == (16, 1)
    assert grid_delta[0].item() == pytest.approx((1 + 3 * 10) / 4)
    assert grid_weight[0].item() == 4
    assert grid_delta[15].item() == 0
    assert grid_weight[15].item() == 0

    grid_delta.sum().backward()
    assert delta.grad is not None
    assert delta.grad[0, 0].item() == pytest.approx(0.25)
    assert delta.grad[1, 0].item() == pytest.approx(0.75)


def test_corner_weights_and_padded_keys() -> None:
    delta = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    weight = torch.arange(1, 9, dtype=torch.float32).reshape(1, 8)
    keys = torch.tensor([[0, 0, 0, 0, -1, -1, -1, -1]])
    value, total = aggregate_corner_predictions(delta, weight, keys, 1)
    assert value.item() == pytest.approx(float((delta[0, :4] * weight[0, :4]).sum() / 10))
    assert total.item() == 10


def test_aggregation_rejects_negative_weights_and_bad_links() -> None:
    delta = torch.zeros(1, 8)
    with pytest.raises(ValueError, match="non-negative"):
        aggregate_corner_predictions(delta, -torch.ones(1, 1), torch.zeros(1, 8, dtype=torch.long), 1)
    with pytest.raises(IndexError):
        aggregate_corner_predictions(delta, torch.ones(1, 1), torch.ones(1, 8, dtype=torch.long), 1)
