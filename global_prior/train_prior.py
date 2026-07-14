"""Train global, local-graph, or independent-token sparse-voxel priors.

CLI contract::

    python -m global_prior.train_prior --config CFG [--override key=value]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
import copy
from dataclasses import dataclass, is_dataclass, replace
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from .checkpoint import (
    instantiate_checkpoint_model,
    load_checkpoint_payload,
    normalization_from_checkpoint,
    restore_training_state,
    save_checkpoint,
)
from .config import ExperimentConfig, dump_config, load_config
from .losses import (
    ComposedPriorLoss,
    PriorLossWeights,
    aggregate_corner_predictions,
    correction_necessity_target,
    gather_grid_corners,
    grid_prediction_from_voxels,
)
from .metrics import binary_auroc, uncertainty_ece_from_error
from .models import GlobalSparseVoxelPrior, LocalBaseline, PerTokenMLPBaseline
from .utils import MetricTracker, RunManifest, move_to_device, resolve_device, seed_everything


MODEL_KINDS = {"global", "local", "mlp"}


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _replace(obj: Any, **changes: Any) -> Any:
    if isinstance(obj, Mapping):
        result = dict(obj)
        result.update(changes)
        return result
    if is_dataclass(obj):
        return replace(obj, **changes)
    result = copy.copy(obj)
    for name, value in changes.items():
        setattr(result, name, value)
    return result


def _clone_batch(batch: Any) -> Any:
    if hasattr(batch, "clone"):
        try:
            return batch.clone()
        except TypeError:
            pass
    return copy.deepcopy(batch)


def _normalization_density_scale(stats: Any | None) -> float:
    if stats is None:
        return 1.0
    value = getattr(stats, "density_std", None)
    if value is None and isinstance(stats, Mapping):
        value = stats.get("density_std")
    if value is None:
        return 1.0
    return float(torch.as_tensor(value).detach().cpu())


def resolve_model_kind(config: ExperimentConfig) -> str:
    requested = str(config.metadata.get("model_kind", "")).lower()
    if requested:
        if requested not in MODEL_KINDS:
            raise ValueError(f"metadata.model_kind must be one of {sorted(MODEL_KINDS)}")
        return requested
    if config.model.global_reasoning:
        return "global"
    return "local" if config.model.local_blocks > 0 else "mlp"


def model_constructor_kwargs(
    config: ExperimentConfig,
    *,
    input_dim: int,
    edge_attr_dim: int = 0,
    num_edge_types: int = 8,
) -> tuple[str, dict[str, Any]]:
    """Translate the stable ExperimentConfig names to exact model kwargs."""

    model = config.model
    kind = resolve_model_kind(config)
    common = {
        "input_dim": int(input_dim),
        "hidden_dim": model.hidden_dim,
        "max_levels": int(config.metadata.get("max_levels", 32)),
        "delta_max": model.max_delta,
        "predict_normals": model.auxiliary_normal,
        "dropout": model.dropout,
        "confidence_fusion": str(config.metadata.get("confidence_fusion", "full")),
        "ambiguity_coefficients": tuple(config.global_prior.ambiguity_coefficients),
    }
    if kind == "global":
        kwargs = {
            **common,
            "num_pre_local_blocks": model.local_blocks,
            "num_post_local_blocks": model.refinement_blocks,
            "num_global_layers": model.global_blocks,
            "num_attention_heads": model.attention_heads,
            "mlp_ratio": model.mlp_expansion,
            "num_edge_types": num_edge_types,
            "edge_attr_dim": edge_attr_dim,
            "max_global_tokens": model.max_global_tokens,
        }
    elif kind == "local":
        kwargs = {
            **common,
            "num_local_blocks": model.local_blocks + model.refinement_blocks,
            "num_capacity_blocks": int(config.metadata.get("local_capacity_blocks", 8)),
            "num_edge_types": num_edge_types,
            "edge_attr_dim": edge_attr_dim,
        }
    else:
        kwargs = {
            **common,
            "num_blocks": max(1, model.local_blocks + model.refinement_blocks + model.global_blocks),
        }
    return kind, kwargs


def build_model(
    config: ExperimentConfig,
    *,
    input_dim: int,
    edge_attr_dim: int = 0,
    num_edge_types: int = 8,
) -> tuple[nn.Module, str, dict[str, Any]]:
    kind, kwargs = model_constructor_kwargs(
        config,
        input_dim=input_dim,
        edge_attr_dim=edge_attr_dim,
        num_edge_types=num_edge_types,
    )
    constructors: dict[str, type[nn.Module]] = {
        "global": GlobalSparseVoxelPrior,
        "local": LocalBaseline,
        "mlp": PerTokenMLPBaseline,
    }
    return constructors[kind](**kwargs), kind, kwargs


def build_prior_loss(config: ExperimentConfig) -> ComposedPriorLoss:
    values = config.loss
    return ComposedPriorLoss(
        PriorLossWeights(
            grid=values.lambda_grid,
            normal=values.lambda_normal,
            correction=values.lambda_delta,
            gate=values.lambda_gate,
            uncertainty=values.lambda_unc,
            invariance=values.lambda_inv,
        ),
        density_kind="charbonnier",
        density_epsilon=values.charbonnier_epsilon,
        surface_tau=values.surface_tau,
        gate_tau=values.gate_tau,
    )


def build_optimizer(model: nn.Module, config: ExperimentConfig) -> torch.optim.Optimizer:
    values = config.optimizer
    if values.name.lower() != "adamw":
        raise ValueError(f"only AdamW is supported, got {values.name!r}")
    return torch.optim.AdamW(
        model.parameters(),
        lr=values.learning_rate,
        weight_decay=values.weight_decay,
        betas=tuple(values.betas),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
    total_steps: int,
) -> LambdaLR | None:
    name = config.optimizer.scheduler.lower()
    if name in {"none", "constant"}:
        return None
    if name != "cosine":
        raise ValueError(f"unsupported scheduler {config.optimizer.scheduler!r}")
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    warmup = min(config.optimizer.warmup_steps, total_steps)

    def multiplier(step: int) -> float:
        if warmup and step < warmup:
            return float(step + 1) / float(warmup)
        if total_steps <= warmup:
            return 1.0
        progress = min(max((step - warmup) / (total_steps - warmup), 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, multiplier)


@dataclass(frozen=True)
class PrecisionPolicy:
    autocast_enabled: bool
    autocast_dtype: torch.dtype | None
    scaler: Any | None
    effective_name: str

    def context(self, device: torch.device) -> Any:
        if not self.autocast_enabled or self.autocast_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=device.type, dtype=self.autocast_dtype)


def precision_policy(requested: str, device: torch.device) -> PrecisionPolicy:
    requested = requested.lower()
    if requested in {"fp32", "float32", "32"}:
        return PrecisionPolicy(False, None, None, "fp32")
    if requested in {"bf16", "bfloat16"}:
        supported = device.type == "cuda" and torch.cuda.is_bf16_supported()
        if supported:
            return PrecisionPolicy(True, torch.bfloat16, None, "bf16")
        return PrecisionPolicy(False, None, None, "fp32")
    if requested in {"fp16", "float16", "16"}:
        if device.type != "cuda":
            return PrecisionPolicy(False, None, None, "fp32")
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler()
        return PrecisionPolicy(True, torch.float16, scaler, "fp16")
    raise ValueError(f"unsupported precision {requested!r}")


def _rand(generator: torch.Generator) -> float:
    return float(torch.rand((), generator=generator))


def _feature_column(batch: Any, aliases: Sequence[str]) -> Tensor | None:
    names = tuple(_get(batch, "feature_names", ()) or ())
    features = _get(batch, "voxel_features")
    if features is None:
        return None
    for alias in aliases:
        for name in (alias, f"evidence.{alias}"):
            if name in names:
                index = names.index(name)
                return features[:, index]
    return None


def _structured_voxel_mask(
    batch: Any,
    config: ExperimentConfig,
    generator: torch.Generator,
) -> Tensor:
    features = _get(batch, "voxel_features")
    if features is None:
        raise AttributeError("batch is missing voxel_features")
    n = features.shape[0]
    result = torch.zeros(n, dtype=torch.bool, device=features.device)
    if n == 0 or not config.masking.enabled or _rand(generator) > config.masking.probability:
        return result
    low, high = config.masking.min_fraction, config.masking.max_fraction
    fraction = low + (high - low) * _rand(generator)
    count = max(1, min(n, int(round(fraction * n))))
    families = config.masking.families or ["random_surface"]
    family = families[int(torch.randint(len(families), (), generator=generator))]
    masks = _get(batch, "masks", {}) or {}

    if family == "random_surface":
        candidates = masks.get("is_surface_candidate") if isinstance(masks, Mapping) else None
        candidates = (
            torch.nonzero(candidates.reshape(-1).bool(), as_tuple=False).flatten()
            if candidates is not None
            else torch.arange(n, device=features.device)
        )
        if candidates.numel():
            order = torch.randperm(candidates.numel(), generator=generator, device=candidates.device)
            result[candidates[order[: min(count, candidates.numel())]]] = True
    elif family in {"spatial_block", "planar_region"}:
        positions = _get(batch, "voxel_positions")
        center = int(torch.randint(n, (), generator=generator))
        distance = (positions - positions[center]).square().sum(dim=-1)
        result[torch.argsort(distance, stable=True)[:count]] = True
    elif family == "octree_branch":
        groups = _get(batch, "coarse_index", _get(batch, "parent_index"))
        if groups is None:
            result[torch.randperm(n, generator=generator, device=features.device)[:count]] = True
        else:
            group = groups[int(torch.randint(n, (), generator=generator))]
            candidates = torch.nonzero(groups.reshape(-1) == group, as_tuple=False).flatten()
            result[candidates] = True
    elif family == "low_visibility":
        visibility = _feature_column(batch, ("visibility_count", "visibility"))
        order = torch.randperm(n, generator=generator, device=features.device) if visibility is None else torch.argsort(visibility, stable=True)
        result[order[:count]] = True
    elif family == "high_photo_residual":
        residual = _feature_column(batch, ("photo_residual_mean", "photometric_residual_mean"))
        order = torch.randperm(n, generator=generator, device=features.device) if residual is None else torch.argsort(residual, descending=True, stable=True)
        result[order[:count]] = True
    elif family == "coarse_voxel":
        levels = _get(batch, "voxel_levels").reshape(-1)
        result[torch.argsort(levels, stable=True)[:count]] = True
    else:
        # Unknown future families remain reproducible and usable rather than
        # silently disabling masking.
        result[torch.randperm(n, generator=generator, device=features.device)[:count]] = True
    if not result.any():
        result[int(torch.randint(n, (), generator=generator))] = True
    return result


def _mask_batch_features(batch: Any, voxel_mask: Tensor, config: ExperimentConfig) -> Any:
    if not voxel_mask.any():
        return batch
    features = _get(batch, "voxel_features").clone()
    names = tuple(_get(batch, "feature_names", ()) or ())
    prefixes: list[str] = []
    if config.masking.mask_geometry:
        prefixes.append("geom.")
    if config.masking.mask_appearance:
        prefixes.append("app.")
    if config.masking.mask_evidence:
        prefixes.append("evidence.")
    columns = [index for index, name in enumerate(names) if any(name.startswith(prefix) for prefix in prefixes)]
    if not columns:
        columns = list(range(features.shape[1]))
    rows = torch.nonzero(voxel_mask, as_tuple=False).flatten()
    feature_columns = torch.tensor(columns, device=features.device, dtype=torch.long)
    features[rows[:, None], feature_columns[None, :]] = 0.0
    masks = dict(_get(batch, "masks", {}) or {})
    masks["training_mask"] = voxel_mask
    return _replace(batch, voxel_features=features, masks=masks)


def _corrupt_state(
    batch: Any,
    config: ExperimentConfig,
    generator: torch.Generator,
    *,
    appearance_only: bool = False,
) -> Any:
    values = config.state_corruption
    if not values.enabled or _rand(generator) > values.probability:
        return batch
    result = _clone_batch(batch)
    features = _get(result, "voxel_features").clone()
    names = tuple(_get(result, "feature_names", ()) or ())

    if not appearance_only and values.density_noise_std > 0:
        input_logits = _get(result, "input_grid_logits")
        noise = torch.randn(input_logits.shape, generator=generator, dtype=input_logits.dtype)
        input_logits = input_logits + values.density_noise_std * noise.to(input_logits.device)
        result = _replace(result, input_grid_logits=input_logits)
        density_columns = [index for index, name in enumerate(names) if name.startswith("geom.corner_logit_")]
        if density_columns:
            feature_noise = torch.randn(
                (features.shape[0], len(density_columns)), generator=generator, dtype=features.dtype
            ).to(features.device)
            features[:, density_columns] += values.density_noise_std * feature_noise

    appearance_columns = [index for index, name in enumerate(names) if name.startswith("app.")]
    if appearance_columns and values.appearance_drop_probability > 0:
        drop = torch.rand(features.shape[0], generator=generator) < values.appearance_drop_probability
        rows = torch.nonzero(drop.to(features.device), as_tuple=False).flatten()
        if rows.numel():
            columns = torch.tensor(appearance_columns, device=features.device)
            features[rows[:, None], columns[None, :]] = 0.0
    evidence_columns = [index for index, name in enumerate(names) if name.startswith("evidence.")]
    if evidence_columns and values.evidence_noise_std > 0:
        noise = torch.randn(
            (features.shape[0], len(evidence_columns)), generator=generator, dtype=features.dtype
        ).to(features.device)
        features[:, evidence_columns] += values.evidence_noise_std * noise
    result = _replace(result, voxel_features=features)

    if not appearance_only and values.normal_noise_degrees > 0:
        normals = _get(result, "voxel_normals")
        if normals is not None:
            scale = math.radians(values.normal_noise_degrees)
            noise = torch.randn(normals.shape, generator=generator, dtype=normals.dtype).to(normals.device)
            normals = torch.nn.functional.normalize(normals + scale * noise, dim=-1, eps=1e-8)
            result = _replace(result, voxel_normals=normals)
    if not appearance_only and values.neighbor_drop_probability > 0:
        edge_index = _get(result, "edge_index")
        edge_count = edge_index.shape[1]
        keep = torch.rand(edge_count, generator=generator) >= values.neighbor_drop_probability
        keep = keep.to(edge_index.device)
        changes = {"edge_index": edge_index[:, keep]}
        for name in ("edge_type", "edge_attr"):
            value = _get(result, name)
            if value is not None:
                changes[name] = value[keep]
        result = _replace(result, **changes)
    return result


def make_training_pair(
    batch: Any,
    config: ExperimentConfig,
    generator: torch.Generator,
    *,
    structured_mask_in_dataset: bool = False,
    state_corruption_in_dataset: bool = False,
) -> tuple[Any, Any | None]:
    """Apply structured masking and reproducible corruption augmentation."""

    existing_masks = _get(batch, "masks", {}) or {}
    already_structured = structured_mask_in_dataset or (
        isinstance(existing_masks, Mapping) and "training_mask" in existing_masks
    )
    masked = (
        _clone_batch(batch)
        if already_structured
        else _mask_batch_features(
            _clone_batch(batch), _structured_voxel_mask(batch, config, generator), config
        )
    )
    primary = masked if state_corruption_in_dataset else _corrupt_state(masked, config, generator)
    if config.loss.lambda_inv <= 0:
        return primary, None
    # Both variants share geometry/masking; only appearance/evidence differs.
    first = _corrupt_state(primary, config, generator, appearance_only=True)
    second = _corrupt_state(primary, config, generator, appearance_only=True)
    return first, second


def split_paired_batch(value: Any) -> tuple[Any, Any | None]:
    if isinstance(value, Mapping) and "batch" in value:
        return value["batch"], value.get("paired_batch")
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return value[0], value[1]
    return value, None


def _optimizer_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    scaler: Any | None,
    gradient_clip: float,
    *,
    accumulation_scale: float = 1.0,
) -> float:
    if scaler is not None:
        scaler.unscale_(optimizer)
    if accumulation_scale != 1.0:
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(accumulation_scale)
    if gradient_clip > 0:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    else:
        norms = [parameter.grad.norm() for parameter in model.parameters() if parameter.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack(norms)) if norms else torch.tensor(0.0)
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    if scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return float(norm.detach().cpu())


@dataclass
class EpochResult:
    metrics: dict[str, float]
    global_step: int
    next_batch: int
    stopped: bool


def train_one_epoch(
    *,
    model: nn.Module,
    loader: Iterable[Any],
    loss_fn: ComposedPriorLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    config: ExperimentConfig,
    device: torch.device,
    precision: PrecisionPolicy,
    augmentation_generator: torch.Generator,
    global_step: int = 0,
    start_batch: int = 0,
    max_steps: int | None = None,
    structured_mask_in_dataset: bool = False,
    state_corruption_in_dataset: bool = False,
) -> EpochResult:
    model.train()
    tracker = MetricTracker()
    optimizer.zero_grad(set_to_none=True)
    accumulation = config.training.gradient_accumulation
    pending = 0
    last_batch = start_batch
    stopped = False
    for batch_index, raw in enumerate(loader):
        if batch_index < start_batch:
            continue
        last_batch = batch_index + 1
        batch, paired = split_paired_batch(raw)
        if paired is None:
            batch, paired = make_training_pair(
                batch,
                config,
                augmentation_generator,
                structured_mask_in_dataset=structured_mask_in_dataset,
                state_corruption_in_dataset=state_corruption_in_dataset,
            )
        batch = move_to_device(batch, device)
        paired = move_to_device(paired, device) if paired is not None else None
        with precision.context(device):
            output = model(batch)
            paired_output = model(paired) if paired is not None else None
            components = loss_fn(output, batch, paired_output=paired_output)
            scaled_loss = components["total"] / accumulation
        if not torch.isfinite(components["total"]):
            raise FloatingPointError(
                f"non-finite training loss at optimizer step {global_step}, batch {batch_index}"
            )
        if precision.scaler is None:
            scaled_loss.backward()
        else:
            precision.scaler.scale(scaled_loss).backward()
        pending += 1
        tracker.update({f"train/{name}": value for name, value in components.items()})
        is_last = hasattr(loader, "__len__") and batch_index + 1 == len(loader)  # type: ignore[arg-type]
        if pending == accumulation or is_last:
            correction = accumulation / pending if pending < accumulation else 1.0
            grad_norm = _optimizer_step(
                model,
                optimizer,
                scheduler,
                precision.scaler,
                config.optimizer.gradient_clip,
                accumulation_scale=correction,
            )
            pending = 0
            global_step += 1
            tracker.update(
                {
                    "train/gradient_norm": grad_norm,
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                }
            )
            if max_steps is not None and global_step >= max_steps:
                stopped = True
                break
    if pending:
        correction = accumulation / pending
        grad_norm = _optimizer_step(
            model,
            optimizer,
            scheduler,
            precision.scaler,
            config.optimizer.gradient_clip,
            accumulation_scale=correction,
        )
        global_step += 1
        tracker.update({"train/gradient_norm": grad_norm})
    return EpochResult(tracker.compute(), global_step, last_batch, stopped)


class ValidationAccumulator:
    def __init__(self, *, density_scale: float = 1.0) -> None:
        self.density_scale = float(density_scale)
        self.grid_error_sum = 0.0
        self.grid_count = 0
        self.surface_error_sum = 0.0
        self.surface_weight_sum = 0.0
        self.normal_error_sum = 0.0
        self.normal_count = 0
        self.masked_baseline_error_sum = 0.0
        self.masked_prediction_error_sum = 0.0
        self.masked_grid_count = 0
        self.correction_abs_sum = 0.0
        self.correction_count = 0
        self.latency_ms: list[float] = []
        self.gate_scores: list[Tensor] = []
        self.gate_labels: list[Tensor] = []
        self.log_variances: list[Tensor] = []
        self.voxel_errors: list[Tensor] = []
        self.losses = MetricTracker()

    def update(
        self,
        output: Any,
        batch: Any,
        components: Mapping[str, Tensor],
        gate_tau: float,
        surface_tau: float,
        latency_ms: float = 0.0,
    ) -> None:
        prediction, _, coverage = grid_prediction_from_voxels(output, batch)
        target = _get(batch, "target_grid_logits").to(prediction)
        valid = coverage > 0
        target_mask = _get(batch, "target_grid_mask")
        if target_mask is not None:
            valid &= target_mask.reshape_as(valid).to(valid.device).bool()
        error = (prediction - target).abs() * self.density_scale
        self.grid_error_sum += float(error[valid].sum().detach().cpu())
        self.grid_count += int(valid.sum())
        voxel_surface = (_get(batch, "masks", {}) or {}).get(
            "is_surface_candidate"
        )
        if voxel_surface is not None:
            voxel_surface = voxel_surface.reshape(-1, 1).to(target)
            surface_weight, _ = aggregate_corner_predictions(
                voxel_surface.expand(-1, 8),
                torch.ones_like(voxel_surface),
                _get(batch, "vox_key"),
                target.shape[0],
            )
            surface_weight = surface_weight.clamp(0.0, 1.0)
        else:
            surface_weight = torch.exp(-target.abs() / max(surface_tau, 1e-8))
        self.surface_error_sum += float(
            (error[valid] * surface_weight[valid]).sum().detach().cpu()
        )
        self.surface_weight_sum += float(surface_weight[valid].sum().detach().cpu())

        input_corner, input_valid = gather_grid_corners(_get(batch, "input_grid_logits"), _get(batch, "vox_key"))
        target_corner, target_valid = gather_grid_corners(target, _get(batch, "vox_key"))
        corner_valid = input_valid & target_valid
        if target_mask is not None:
            target_corner_mask, mask_links_valid = gather_grid_corners(
                target_mask.to(target), _get(batch, "vox_key")
            )
            corner_valid &= mask_links_valid & target_corner_mask.bool()
        gate_target = correction_necessity_target(
            input_corner, target_corner, tau=gate_tau, corner_mask=corner_valid
        )
        voxel_valid = corner_valid.any(dim=-1, keepdim=True)
        predicted_gate = _get(output, "voxel_gate")
        self.gate_scores.append(predicted_gate[voxel_valid].detach().float().cpu())
        self.gate_labels.append((gate_target[voxel_valid] >= 0.5).detach().cpu())
        target_delta = target_corner - input_corner
        per_voxel_error = torch.where(
            corner_valid,
            (_get(output, "voxel_corner_delta") - target_delta).abs(),
            torch.zeros_like(target_delta),
        ).sum(dim=-1, keepdim=True) / corner_valid.sum(dim=-1, keepdim=True).clamp_min(1)
        self.log_variances.append(_get(output, "log_variance")[voxel_valid].detach().float().cpu())
        self.voxel_errors.append(per_voxel_error[voxel_valid].detach().float().cpu())
        effective_gate = _get(output, "fused_gate")
        if effective_gate is None:
            effective_gate = predicted_gate
        effective_delta = _get(output, "voxel_corner_delta") * effective_gate
        self.correction_abs_sum += float(
            (effective_delta.abs() * self.density_scale).sum().detach().cpu()
        )
        self.correction_count += effective_delta.numel()
        training_mask = (_get(batch, "masks", {}) or {}).get("training_mask")
        if training_mask is not None:
            masked_voxels = training_mask.reshape(-1).bool().to(corner_valid.device)
            masked_grid = torch.zeros_like(valid)
            masked_keys = _get(batch, "vox_key")[masked_voxels].reshape(-1).long()
            masked_keys = masked_keys[
                (masked_keys >= 0) & (masked_keys < masked_grid.shape[0])
            ]
            if masked_keys.numel():
                masked_grid[torch.unique(masked_keys), 0] = True
            selected_grid = masked_grid & valid
            if selected_grid.any():
                self.masked_baseline_error_sum += float(
                    (
                        (_get(batch, "input_grid_logits").to(target) - target).abs()
                        * self.density_scale
                    )[selected_grid]
                    .sum()
                    .detach()
                    .cpu()
                )
                self.masked_prediction_error_sum += float(
                    (error[selected_grid])
                    .sum()
                    .detach()
                    .cpu()
                )
                self.masked_grid_count += int(selected_grid.sum())
        predicted_normal = _get(output, "auxiliary_normal")
        target_normal = _get(batch, "target_normals")
        if predicted_normal is not None and target_normal is not None:
            normal_valid = _get(batch, "target_normal_mask")
            if normal_valid is None:
                normal_valid = torch.isfinite(target_normal).all(dim=-1)
            normal_valid = normal_valid.reshape(-1).bool().to(predicted_normal.device)
            if normal_valid.any():
                prediction_unit = torch.nn.functional.normalize(
                    predicted_normal[normal_valid], dim=-1, eps=1e-8
                )
                target_unit = torch.nn.functional.normalize(
                    target_normal[normal_valid].to(predicted_normal), dim=-1, eps=1e-8
                )
                angle = torch.rad2deg(
                    torch.acos((prediction_unit * target_unit).sum(-1).clamp(-1, 1))
                )
                self.normal_error_sum += float(angle.sum().detach().cpu())
                self.normal_count += angle.numel()
        self.latency_ms.append(float(latency_ms))
        self.losses.update({f"val/{name}": value for name, value in components.items()})

    def compute(self) -> dict[str, float]:
        result = self.losses.compute()
        result["val/grid_mae"] = (
            self.grid_error_sum / self.grid_count if self.grid_count else float("nan")
        )
        result["val/surface_weighted_grid_mae"] = (
            self.surface_error_sum / self.surface_weight_sum
            if self.surface_weight_sum
            else float("nan")
        )
        result["val/normal_angular_error_degrees"] = (
            self.normal_error_sum / self.normal_count if self.normal_count else float("nan")
        )
        result["val/masked_region_recovery"] = (
            1.0 - self.masked_prediction_error_sum / self.masked_baseline_error_sum
            if self.masked_grid_count and self.masked_baseline_error_sum > 0
            else float("nan")
        )
        result["val/correction_abs_mean"] = (
            self.correction_abs_sum / self.correction_count
            if self.correction_count
            else float("nan")
        )
        result["val/inference_latency_ms"] = (
            sum(self.latency_ms) / len(self.latency_ms) if self.latency_ms else float("nan")
        )
        scores = torch.cat(self.gate_scores) if self.gate_scores else torch.empty(0)
        labels = torch.cat(self.gate_labels) if self.gate_labels else torch.empty(0, dtype=torch.bool)
        result["val/gate_auroc"] = float(binary_auroc(scores, labels)) if scores.numel() else float("nan")
        log_variance = torch.cat(self.log_variances) if self.log_variances else torch.empty(0)
        errors = torch.cat(self.voxel_errors) if self.voxel_errors else torch.empty(0)
        result["val/calibration_ece"] = (
            float(uncertainty_ece_from_error(log_variance, errors))
            if errors.numel()
            else float("nan")
        )
        return result


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: Iterable[Any],
    loss_fn: ComposedPriorLoss,
    *,
    device: torch.device,
    precision: PrecisionPolicy,
    gate_tau: float,
    density_scale: float = 1.0,
) -> dict[str, float]:
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    accumulator = ValidationAccumulator(density_scale=density_scale)
    seen = 0
    for raw in loader:
        batch, _ = split_paired_batch(raw)
        batch = move_to_device(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with precision.context(device):
            output = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = (time.perf_counter() - started) * 1000.0
        with precision.context(device):
            components = loss_fn(output, batch)
        accumulator.update(
            output,
            batch,
            components,
            gate_tau,
            loss_fn.surface_tau,
            latency_ms,
        )
        seen += 1
    if seen == 0:
        raise ValueError("validation loader contains no batches")
    result = accumulator.compute()
    result["val/model_memory_mb"] = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    ) / (1024.0**2)
    if device.type == "cuda":
        result["val/peak_cuda_memory_mb"] = torch.cuda.max_memory_allocated(device) / (
            1024.0**2
        )
    return result


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(dict(payload), sort_keys=True, allow_nan=True) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    import random

    import numpy as np

    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def make_loader(
    dataset: Dataset[Any],
    *,
    config: ExperimentConfig,
    collate_fn: Any,
    training: bool,
    epoch: int = 0,
) -> DataLoader[Any]:
    generator = torch.Generator().manual_seed(config.training.seed + (epoch if training else 100_000))
    return DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=training and not config.training.overfit,
        num_workers=config.training.num_workers,
        collate_fn=collate_fn,
        generator=generator,
        worker_init_fn=_worker_seed,
        persistent_workers=config.training.num_workers > 0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def _resolve_data_api() -> tuple[type[Dataset[Any]], Any, Any]:
    try:
        from .data import collate as collate_module
        from .data import dataset as dataset_module
    except ImportError as error:
        raise RuntimeError(
            "voxel-prior dataset support is unavailable; expected global_prior.data.dataset "
            "and global_prior.data.collate"
        ) from error
    dataset_type = next(
        (
            getattr(dataset_module, name)
            for name in ("VoxelPriorDataset", "VoxelPairDataset", "VoxelSceneDataset")
            if hasattr(dataset_module, name)
        ),
        None,
    )
    collate_fn = next(
        (
            getattr(collate_module, name)
            for name in (
                "collate_voxel_prior_batches",
                "collate_voxel_batches",
                "voxel_prior_collate",
            )
            if hasattr(collate_module, name)
        ),
        None,
    )
    if dataset_type is None or collate_fn is None:
        raise RuntimeError("data modules do not expose VoxelPriorDataset and a voxel collate function")
    return dataset_type, collate_fn, dataset_module


def _discover_files(directories: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    missing: list[str] = []
    for directory in directories:
        path = Path(directory)
        if not path.exists():
            missing.append(str(path))
            continue
        if path.is_file():
            files.append(path)
        else:
            files.extend(sorted(item for item in path.rglob("*.pt") if item.is_file()))
            files.extend(sorted(item for item in path.rglob("*.pth") if item.is_file()))
    files = sorted(set(files))
    if not files:
        detail = f" Missing paths: {', '.join(missing)}." if missing else ""
        raise FileNotFoundError(
            f"no voxel-scene .pt/.pth files found under {list(directories)}.{detail}"
        )
    return files


def _validate_disjoint_scene_splits(
    train_files: Sequence[Path],
    val_files: Sequence[Path],
    *,
    allow_overlap: bool = False,
) -> None:
    """Reject scene-identity leakage outside the explicit one-scene overfit phase."""

    if allow_overlap:
        return
    from .data.scene_format import VoxelScene

    train_ids = {VoxelScene.load(path).scene_id for path in train_files}
    val_ids = {VoxelScene.load(path).scene_id for path in val_files}
    overlap = sorted(train_ids & val_ids)
    if overlap:
        raise ValueError(
            "training and validation splits share scene identities "
            f"{overlap}; use disjoint scenes or set training.overfit=true for the "
            "explicit one-scene diagnostic"
        )


def _construct_dataset(
    dataset_type: type[Dataset[Any]],
    files: Sequence[Path],
    *,
    normalizer: Any | None,
    config: ExperimentConfig,
    training: bool,
) -> Dataset[Any]:
    import inspect

    signature = inspect.signature(dataset_type)
    parameters = signature.parameters
    kwargs: dict[str, Any] = {}
    if "normalizer" in parameters:
        kwargs["normalizer"] = normalizer
    elif "normalization" in parameters:
        kwargs["normalization"] = normalizer
    if "coarse_level_offset" in parameters:
        kwargs["coarse_level_offset"] = config.model.coarse_level_offset
    if "seed" in parameters:
        kwargs["seed"] = config.training.seed
    if "require_targets" in parameters:
        kwargs["require_targets"] = True
    if "append_mask_indicators" in parameters:
        # Mask indicators are part of the checkpointed canonical schema; clean
        # samples provide the same columns filled with zero.
        kwargs["append_mask_indicators"] = True
    if "fixed_augmentations" in parameters:
        kwargs["fixed_augmentations"] = bool(training and config.training.overfit)
    use_masks = config.masking.enabled and (
        training or config.masking.validation_enabled
    )
    if use_masks and "masking_config" in parameters:
        from .data.masking import MaskingConfig as DataMaskingConfig

        family_aliases = {"high_photo_residual": "high_photometric_residual"}
        kwargs["masking_config"] = DataMaskingConfig(
            min_fraction=config.masking.min_fraction,
            max_fraction=config.masking.max_fraction,
            families=tuple(family_aliases.get(name, name) for name in config.masking.families),
            corner_probability=1.0 if config.masking.mask_geometry else 0.0,
            normal_probability=1.0 if config.masking.mask_geometry else 0.0,
            appearance_probability=1.0 if config.masking.mask_appearance else 0.0,
            depth_probability=1.0 if config.masking.mask_evidence else 0.0,
            photometric_probability=1.0 if config.masking.mask_evidence else 0.0,
            neighbor_probability=1.0,
        )
        if "masking_probability" in parameters:
            kwargs["masking_probability"] = config.masking.probability
    if training and config.state_corruption.enabled and "geometry_corruption" in parameters:
        from .data.corruption import GeometryCorruptionConfig

        values = config.state_corruption
        severity_scale = (1.0, 1.75, 2.5)[values.severity - 1]
        kwargs["geometry_corruption"] = GeometryCorruptionConfig(
            severity=values.severity,
            density_noise=values.density_noise_std > 0,
            normal_perturbation=values.normal_noise_degrees > 0,
            drop_local_neighbors=values.neighbor_drop_probability > 0,
            coarsen_branches=values.coarsen_branches,
            remove_appearance=values.appearance_drop_probability > 0,
            perturb_depth_disagreement=values.evidence_noise_std > 0,
            incomplete_subdivision=values.incomplete_subdivision,
            density_noise_std=values.density_noise_std * severity_scale,
            normal_noise_degrees=values.normal_noise_degrees * severity_scale,
            neighbor_drop_probability=min(
                1.0, values.neighbor_drop_probability * severity_scale
            ),
            appearance_drop_probability=min(
                1.0, values.appearance_drop_probability * severity_scale
            ),
            evidence_noise_std=values.evidence_noise_std * severity_scale,
        )
        if "geometry_corruption_probability" in parameters:
            kwargs["geometry_corruption_probability"] = values.probability
    source: Any = list(files)
    for name in ("files", "paths", "scene_paths"):
        if name in parameters:
            kwargs[name] = source
            return dataset_type(**kwargs)
    return dataset_type(source, **kwargs)


def _normalizer_for_files(dataset_module: Any, files: Sequence[Path]) -> tuple[Any | None, Any | None]:
    if hasattr(dataset_module, "fit_dataset_normalizer"):
        normalizer = dataset_module.fit_dataset_normalizer(files)
        return normalizer, getattr(normalizer, "stats", normalizer)
    from .data.normalization import SceneNormalizer, fit_normalization_stats
    from .data.scene_format import VoxelScene

    scenes = [VoxelScene.load(path) for path in files]
    stats = fit_normalization_stats(scenes)
    return SceneNormalizer(stats), stats


def _schema_from_batch(batch: Any) -> tuple[int, tuple[str, ...], tuple[str, ...], tuple[str, ...], int, int]:
    features = _get(batch, "voxel_features")
    if features is None or features.ndim != 2:
        raise ValueError("dataset batch must provide voxel_features [N, F]")
    input_dim = int(features.shape[1])
    feature_names = tuple(_get(batch, "feature_names", ()) or ())
    if feature_names and len(feature_names) != input_dim:
        raise ValueError("batch feature_names does not match voxel feature width")
    evidence_names = tuple(_get(batch, "evidence_names", ()) or ())
    if not evidence_names:
        evidence_names = tuple(
            name.removeprefix("evidence.")
            for name in feature_names
            if name.startswith("evidence.")
        )
    masks = _get(batch, "masks", {}) or {}
    mask_names = tuple(sorted(masks)) if isinstance(masks, Mapping) else ()
    edge_attr = _get(batch, "edge_attr")
    edge_attr_dim = int(edge_attr.shape[1]) if edge_attr is not None else 0
    edge_type = _get(batch, "edge_type")
    num_edge_types = max(1, int(edge_type.max()) + 1) if edge_type is not None and edge_type.numel() else 1
    return input_dim, feature_names, evidence_names, mask_names, edge_attr_dim, num_edge_types


def run_training(
    config: ExperimentConfig,
    *,
    train_dataset: Dataset[Any] | None = None,
    val_dataset: Dataset[Any] | None = None,
    collate_fn: Any | None = None,
    normalization_stats: Any | None = None,
    command: Sequence[str] | None = None,
    allow_legacy_pickle: bool = False,
) -> dict[str, Any]:
    """Run training; injectable datasets keep CPU smoke tests lightweight."""

    seed_everything(config.training.seed, config.training.deterministic)
    device = resolve_device(config.training.device)
    if config.training.validate_every <= 0 or config.training.save_every <= 0:
        raise ValueError("training.validate_every and training.save_every must be positive")
    if config.training.batch_size <= 0:
        raise ValueError("training.batch_size must be positive")
    policy = precision_policy(config.training.precision, device)
    if policy.effective_name != config.training.precision.lower():
        print(
            f"Requested precision {config.training.precision!r} is unsupported on {device}; using fp32.",
            file=sys.stderr,
        )

    preloaded_resume = (
        load_checkpoint_payload(
            config.training.resume,
            map_location="cpu",
            allow_legacy_pickle=allow_legacy_pickle,
        )
        if config.training.resume
        else None
    )
    if train_dataset is None:
        dataset_type, native_collate, dataset_module = _resolve_data_api()
        train_files = _discover_files(config.training.train_dirs)
        val_files = _discover_files(config.training.val_dirs)
        _validate_disjoint_scene_splits(
            train_files,
            val_files,
            allow_overlap=config.training.overfit,
        )
        if preloaded_resume is not None:
            normalization_stats = normalization_from_checkpoint(preloaded_resume)
            if normalization_stats is None:
                raise ValueError("resume checkpoint does not contain normalization statistics")
            from .data.normalization import SceneNormalizer

            normalizer = SceneNormalizer(normalization_stats)
        else:
            normalizer, normalization_stats = _normalizer_for_files(
                dataset_module, train_files
            )
        train_dataset = _construct_dataset(
            dataset_type,
            train_files,
            normalizer=normalizer,
            config=config,
            training=True,
        )
        val_dataset = _construct_dataset(
            dataset_type,
            val_files,
            normalizer=normalizer,
            config=config,
            training=False,
        )
        collate_fn = native_collate
    if val_dataset is None:
        raise ValueError("validation dataset is required")
    if len(train_dataset) == 0:
        raise ValueError("training dataset contains no samples")
    if len(val_dataset) == 0:
        raise ValueError("validation dataset contains no samples")
    if collate_fn is None:
        collate_fn = lambda values: values[0] if len(values) == 1 else values

    inspection_loader = make_loader(
        train_dataset, config=config, collate_fn=collate_fn, training=False
    )
    try:
        inspection_batch = next(iter(inspection_loader))
    except StopIteration as error:
        raise ValueError("training dataset produced no batches") from error
    inspection_batch, _ = split_paired_batch(inspection_batch)
    schema = _schema_from_batch(inspection_batch)
    input_dim, feature_names, evidence_names, mask_names, edge_attr_dim, num_edge_types = schema
    if config.model.input_dim not in {0, input_dim}:
        raise ValueError(
            f"config model.input_dim={config.model.input_dim} does not match dataset width {input_dim}; "
            "set model.input_dim=0 to infer and checkpoint the ordered feature schema"
        )

    steps_per_epoch = math.ceil(
        math.ceil(len(train_dataset) / config.training.batch_size)
        / config.training.gradient_accumulation
    )
    configured_steps = steps_per_epoch * config.training.epochs
    total_steps = config.training.max_steps or configured_steps
    if total_steps <= 0:
        raise ValueError("training configuration yields no optimizer steps")

    resume_payload = None
    if config.training.resume:
        resume_payload = load_checkpoint_payload(
            config.training.resume,
            map_location=device,
            allow_legacy_pickle=allow_legacy_pickle,
        )
        model, resume_payload = instantiate_checkpoint_model(
            resume_payload, device=device
        )
        stored_schema = resume_payload["schema"]
        if int(stored_schema["input_dim"]) != input_dim:
            raise ValueError("resume checkpoint input_dim does not match the dataset")
        if feature_names and tuple(stored_schema.get("feature_names", ())) != feature_names:
            raise ValueError("resume checkpoint feature order does not match the dataset")
        model_kind = resume_payload["model"]["kind"]
        constructor_kwargs = dict(resume_payload["model"]["constructor_kwargs"])
    else:
        model, model_kind, constructor_kwargs = build_model(
            config,
            input_dim=input_dim,
            edge_attr_dim=edge_attr_dim,
            num_edge_types=max(8, num_edge_types),
        )
        model.to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, total_steps)
    loss_fn = build_prior_loss(config)
    augmentation_generator = torch.Generator().manual_seed(config.training.seed + 31_337)
    start_epoch = 0
    start_batch = 0
    global_step = 0
    best_metrics: dict[str, float] = {}
    if resume_payload is not None:
        state = restore_training_state(
            resume_payload,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=policy.scaler,
            data_generator=augmentation_generator,
        )
        start_epoch, start_batch = state.epoch, state.batch_in_epoch
        global_step, best_metrics = state.global_step, state.best_metrics

    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dump_config(config, output_dir / "resolved_config.yaml")
    RunManifest.create(
        name=config.name,
        seed=config.training.seed,
        config=config.to_dict(),
        command=list(command or sys.argv),
        device=device,
        metadata={
            "model_kind": model_kind,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "effective_precision": policy.effective_name,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
        },
    ).write(output_dir / "run_manifest.json")

    last_validation: dict[str, float] = {}
    stopped = False
    native_structured_masking = getattr(train_dataset, "masking_config", None) is not None
    native_state_corruption = getattr(train_dataset, "geometry_corruption", None) is not None
    for epoch in range(start_epoch, config.training.epochs):
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(0 if config.training.overfit else epoch)
        if config.training.overfit:
            # Freeze any fallback batch-side augmentation as well as the
            # native dataset mask for the Section 19.1 diagnostic.
            augmentation_generator.manual_seed(config.training.seed + 31_337)
        train_loader = make_loader(
            train_dataset, config=config, collate_fn=collate_fn, training=True, epoch=epoch
        )
        result = train_one_epoch(
            model=model,
            loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            device=device,
            precision=policy,
            augmentation_generator=augmentation_generator,
            global_step=global_step,
            start_batch=start_batch if epoch == start_epoch else 0,
            max_steps=config.training.max_steps,
            structured_mask_in_dataset=native_structured_masking,
            state_corruption_in_dataset=native_state_corruption,
        )
        global_step = result.global_step
        stopped = result.stopped
        next_epoch = epoch if stopped and result.next_batch < len(train_loader) else epoch + 1
        next_batch = result.next_batch if next_epoch == epoch else 0
        record: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            **result.metrics,
        }
        should_validate = (epoch + 1) % config.training.validate_every == 0 or stopped
        if should_validate:
            val_loader = make_loader(
                val_dataset, config=config, collate_fn=collate_fn, training=False, epoch=epoch
            )
            last_validation = evaluate_loader(
                model,
                val_loader,
                loss_fn,
                device=device,
                precision=policy,
                gate_tau=config.loss.gate_tau,
                density_scale=_normalization_density_scale(normalization_stats),
            )
            record.update(last_validation)
        _append_jsonl(output_dir / "metrics.jsonl", record)

        grid_mae = last_validation.get("val/grid_mae", float("inf"))
        previous_best = best_metrics.get("val/grid_mae", float("inf"))
        improved = math.isfinite(grid_mae) and grid_mae < previous_best
        if improved:
            best_metrics = dict(last_validation)

        checkpoint_kwargs = dict(
            model=model,
            model_kind=model_kind,
            model_kwargs=constructor_kwargs,
            input_dim=input_dim,
            feature_names=feature_names,
            evidence_names=evidence_names,
            mask_names=mask_names,
            normalization_stats=normalization_stats,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=policy.scaler,
            epoch=next_epoch,
            batch_in_epoch=next_batch,
            global_step=global_step,
            best_metrics=best_metrics,
            config=config,
            data_generator=augmentation_generator,
            extra={"effective_precision": policy.effective_name},
        )
        save_checkpoint(output_dir / "latest.pt", **checkpoint_kwargs)
        if improved:
            save_checkpoint(output_dir / "best.pt", **checkpoint_kwargs)
        if (epoch + 1) % config.training.save_every == 0:
            save_checkpoint(output_dir / f"epoch_{epoch + 1:04d}.pt", **checkpoint_kwargs)
        if stopped:
            break

    return {
        "model": model,
        "global_step": global_step,
        "best_metrics": best_metrics,
        "last_validation": last_validation,
        "output_dir": output_dir,
        "stopped": stopped,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True, help="YAML experiment config")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="validated dotted configuration override",
    )
    parser.add_argument(
        "--allow-legacy-pickle",
        action="store_true",
        help="Allow Python pickle only for a trusted legacy prior checkpoint",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    config = load_config(arguments.config, arguments.override)
    run_training(
        config,
        command=[sys.executable, "-m", "global_prior.train_prior", *(argv or sys.argv[1:])],
        allow_legacy_pickle=arguments.allow_legacy_pickle,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
