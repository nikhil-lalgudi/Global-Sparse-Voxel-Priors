import pytest
import torch

from global_prior.metrics import (
    binary_auroc,
    expected_calibration_error,
    masked_render_metrics,
    masked_region_recovery,
    normal_angular_error_degrees,
)


def test_auroc_perfect_and_tie_aware() -> None:
    assert binary_auroc(torch.tensor([0.1, 0.2, 0.8, 0.9]), torch.tensor([0, 0, 1, 1])) == 1
    assert binary_auroc(torch.ones(4), torch.tensor([0, 0, 1, 1])) == pytest.approx(0.5)


def test_expected_calibration_error() -> None:
    confidence = torch.tensor([0.1, 0.9])
    correctness = torch.tensor([0.0, 1.0])
    assert expected_calibration_error(confidence, correctness, bins=2) == pytest.approx(0.1)


def test_normal_angle_and_recovery() -> None:
    prediction = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    target = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert normal_angular_error_degrees(prediction, target) == pytest.approx(45.0)
    recovery = masked_region_recovery(
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.5, 1.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([True, False]),
    )
    assert recovery == pytest.approx(0.5)


def test_masked_render_metrics_ignore_pixels_outside_region() -> None:
    target = torch.zeros(3, 2, 2)
    prediction = target.clone()
    prediction[:, 0, 0] = 0.5
    prediction[:, 1, 1] = 1.0
    values = masked_render_metrics(
        prediction,
        target,
        torch.tensor([[True, False], [False, False]]),
    )
    assert values["MAE"] == pytest.approx(0.5)
    assert values["PSNR"] == pytest.approx(20 * torch.log10(torch.tensor(2.0)).item())
    assert values["pixel_fraction"] == pytest.approx(0.25)
