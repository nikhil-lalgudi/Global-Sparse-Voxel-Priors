"""Prior-only, ambiguity-region, and robustness metrics from Section 21."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor


def _column(value: Tensor) -> Tensor:
    return value.reshape(-1, 1)


def masked_mean(value: Tensor, mask: Tensor | None = None, weight: Tensor | None = None) -> Tensor:
    if mask is None:
        mask = torch.ones_like(value, dtype=torch.bool)
    else:
        mask = torch.broadcast_to(mask.to(device=value.device, dtype=torch.bool), value.shape)
    effective_weight = mask.to(value.dtype)
    if weight is not None:
        effective_weight = effective_weight * torch.broadcast_to(weight.to(value), value.shape)
    return (value * effective_weight).sum() / effective_weight.sum().clamp_min(1)


def grid_logit_mae(
    prediction: Tensor,
    target: Tensor,
    *,
    mask: Tensor | None = None,
    surface_weight: Tensor | None = None,
) -> Tensor:
    return masked_mean((_column(prediction) - _column(target)).abs(), mask, surface_weight)


def normal_angular_error_degrees(
    prediction: Tensor,
    target: Tensor,
    *,
    mask: Tensor | None = None,
) -> Tensor:
    prediction = torch.nn.functional.normalize(prediction, dim=-1, eps=1e-8)
    target = torch.nn.functional.normalize(target, dim=-1, eps=1e-8)
    cosine = (prediction * target).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    angle = torch.rad2deg(torch.acos(cosine))
    return masked_mean(angle, mask)


def binary_auroc(scores: Tensor, labels: Tensor) -> Tensor:
    """Tie-aware AUROC without a scikit-learn dependency."""

    scores = scores.reshape(-1).float()
    labels = labels.reshape(-1).bool()
    finite = torch.isfinite(scores)
    scores, labels = scores[finite], labels[finite]
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return scores.new_tensor(float("nan"))
    order = torch.argsort(scores, stable=True)
    sorted_scores = scores[order]
    ranks = torch.arange(1, scores.numel() + 1, device=scores.device, dtype=torch.float32)
    # Replace tied ordinal ranks by the average tied rank.
    unique, inverse, counts = torch.unique_consecutive(
        sorted_scores, return_inverse=True, return_counts=True
    )
    del unique
    rank_sums = torch.zeros(counts.numel(), device=scores.device).index_add_(0, inverse, ranks)
    average_ranks = rank_sums / counts
    tied_ranks = average_ranks[inverse]
    positive_rank_sum = tied_ranks[labels[order]].sum()
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def expected_calibration_error(
    confidence: Tensor,
    correctness: Tensor,
    *,
    bins: int = 15,
    mask: Tensor | None = None,
) -> Tensor:
    if bins <= 0:
        raise ValueError("bins must be positive")
    confidence = confidence.reshape(-1).float().clamp(0.0, 1.0)
    correctness = correctness.reshape(-1).float().clamp(0.0, 1.0)
    valid = torch.isfinite(confidence) & torch.isfinite(correctness)
    if mask is not None:
        valid &= mask.reshape(-1).to(device=valid.device, dtype=torch.bool)
    confidence, correctness = confidence[valid], correctness[valid]
    if confidence.numel() == 0:
        return confidence.new_tensor(float("nan"))
    indices = torch.clamp((confidence * bins).long(), max=bins - 1)
    ece = confidence.new_zeros(())
    for index in range(bins):
        selected = indices == index
        if selected.any():
            fraction = selected.float().mean()
            ece += fraction * (confidence[selected].mean() - correctness[selected].mean()).abs()
    return ece


def uncertainty_ece_from_error(
    log_variance: Tensor,
    absolute_error: Tensor,
    *,
    error_scale: float = 0.25,
    bins: int = 15,
    mask: Tensor | None = None,
) -> Tensor:
    if error_scale <= 0:
        raise ValueError("error_scale must be positive")
    variance = torch.exp(log_variance.clamp(-12, 12))
    confidence = torch.exp(-variance)
    correctness = torch.exp(-absolute_error / error_scale)
    return expected_calibration_error(confidence, correctness, bins=bins, mask=mask)


def masked_region_recovery(
    input_value: Tensor,
    prediction: Tensor,
    target: Tensor,
    region_mask: Tensor,
) -> Tensor:
    """Fraction of original absolute error removed in a selected region."""

    baseline = masked_mean((input_value - target).abs(), region_mask)
    residual = masked_mean((prediction - target).abs(), region_mask)
    return 1.0 - residual / baseline.clamp_min(torch.finfo(baseline.dtype).eps)


def robustness_ratio(
    clean: float | Tensor,
    corrupted: float | Tensor,
    *,
    higher_is_better: bool,
) -> float:
    clean_value, corrupted_value = float(clean), float(corrupted)
    if clean_value == 0 or corrupted_value == 0:
        return float("nan")
    return corrupted_value / clean_value if higher_is_better else corrupted_value / clean_value


def robustness_report(
    clean: Mapping[str, float],
    corrupted: Mapping[str, float],
    higher_is_better: Mapping[str, bool],
) -> dict[str, float]:
    result: dict[str, float] = {}
    for name in sorted(set(clean) & set(corrupted)):
        result[f"{name}/absolute_degradation"] = (
            clean[name] - corrupted[name]
            if higher_is_better.get(name, True)
            else corrupted[name] - clean[name]
        )
        result[f"{name}/ratio"] = robustness_ratio(
            clean[name], corrupted[name], higher_is_better=higher_is_better.get(name, True)
        )
    return result


def masked_render_metrics(
    prediction: Tensor,
    target: Tensor,
    region_mask: Tensor,
) -> dict[str, Tensor]:
    """Compute image metrics only over a named ambiguous pixel region.

    ``prediction`` and ``target`` may be ``[C,H,W]`` or ``[B,C,H,W]``.
    The mask may be ``[H,W]`` or carry singleton batch/channel axes.  PSNR
    and MAE are reduced over selected pixels and all color channels; the
    returned region fraction is independent of channel count.
    """

    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    if prediction.ndim == 3:
        prediction = prediction.unsqueeze(0)
        target = target.unsqueeze(0)
    if prediction.ndim != 4:
        raise ValueError("render tensors must have shape [C,H,W] or [B,C,H,W]")
    mask = region_mask.to(device=prediction.device, dtype=torch.bool)
    while mask.ndim < 4:
        mask = mask.unsqueeze(0)
    if mask.shape[-2:] != prediction.shape[-2:]:
        raise ValueError("region mask and render spatial dimensions do not match")
    try:
        mask = torch.broadcast_to(
            mask,
            (prediction.shape[0], 1, prediction.shape[-2], prediction.shape[-1]),
        )
    except RuntimeError as error:
        raise ValueError("region mask batch dimension is not broadcastable") from error
    selected_pixels = mask.sum()
    if not bool(selected_pixels):
        nan = prediction.new_tensor(float("nan"))
        return {"PSNR": nan, "MAE": nan, "pixel_fraction": prediction.new_zeros(())}
    channel_mask = mask.expand(-1, prediction.shape[1], -1, -1)
    error = prediction - target
    denominator = channel_mask.sum().to(prediction.dtype)
    mse = error.square().masked_select(channel_mask).sum() / denominator
    mae = error.abs().masked_select(channel_mask).sum() / denominator
    psnr_value = -10.0 * torch.log10(mse.clamp_min(torch.finfo(mse.dtype).tiny))
    fraction = selected_pixels.to(prediction.dtype) / mask.numel()
    return {"PSNR": psnr_value, "MAE": mae, "pixel_fraction": fraction}
