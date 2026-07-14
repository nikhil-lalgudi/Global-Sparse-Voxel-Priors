"""Frozen-prior runtime adapter for periodic GeoSVR corrections/regularization."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Any, Mapping

import torch

from global_prior.checkpoint import LoadedPrior, load_prior_checkpoint
from global_prior.data.collate import make_voxel_prior_sample
from global_prior.data.scene_format import VoxelScene
from global_prior.utils import move_to_device

from .correction import (
    CorrectionStats,
    apply_global_correction,
    frozen_prior_regularization,
    prepare_grid_correction,
)
from .evidence import EvidenceBuffer
from .exporter import VoxelStateExporter


def _cfg(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _evidence_column(scene: VoxelScene, names: tuple[str, ...]) -> torch.Tensor | None:
    for name in names:
        value = scene.evidence_column(name)
        if value is not None:
            return value.reshape(-1, 1)
    return None


def _evidence_validity(scene: VoxelScene, names: tuple[str, ...]) -> torch.Tensor | None:
    for name in names:
        if scene.evidence_column(name) is None:
            continue
        for mask_name in (f"has_evidence_{name}", f"evidence_valid_{name}"):
            value = scene.mask_column(mask_name)
            if value is not None:
                return value.reshape(-1, 1)
        value = scene.evidence_column(name)
        return torch.isfinite(value).reshape(-1, 1) if value is not None else None
    return None


def validate_runtime_config(config: Any) -> None:
    mode = str(_cfg(config, "mode", "correction"))
    if mode not in {"correction", "regularization"}:
        raise ValueError(f"unsupported enabled global-prior mode {mode!r}")
    start = int(_cfg(config, "start_iter", 5000))
    end = int(_cfg(config, "end_iter", 16000))
    if start > end:
        raise ValueError("global_prior.start_iter must not exceed end_iter")
    if int(_cfg(config, "interval", 1000)) <= 0:
        raise ValueError("global_prior.interval must be positive")
    if not 0.0 < float(_cfg(config, "step_size", 0.1)) <= 1.0:
        raise ValueError("global_prior.step_size must lie in (0, 1]")
    if float(_cfg(config, "max_grid_delta", 0.5)) <= 0:
        raise ValueError("global_prior.max_grid_delta must be positive")
    if not 0.0 <= float(_cfg(config, "momentum_keep", 0.0)) <= 1.0:
        raise ValueError("global_prior.momentum_keep must lie in [0, 1]")
    if int(_cfg(config, "max_global_tokens", 512)) <= 0:
        raise ValueError("global_prior.max_global_tokens must be positive")


def _filter_disabled_evidence(
    scene: VoxelScene,
    *,
    use_photo_stats: bool,
    use_depth_stats: bool,
    use_multiview_stats: bool,
) -> VoxelScene:
    disabled: set[str] = set()
    if not use_photo_stats:
        disabled.update(
            {"photo_residual_mean", "photo_residual_variance", "photometric_residual"}
        )
    if not use_depth_stats:
        disabled.update({"depth_residual", "depth_disagreement"})
    if not use_multiview_stats:
        disabled.update(
            {
                "multiview_reprojection_error",
                "reprojection_error",
                "ncc_valid_count",
                "ncc_score",
            }
        )
    selected = [
        index for index, name in enumerate(scene.evidence_names) if name in disabled
    ]
    if not selected:
        return scene
    evidence = scene.token_evidence.clone()
    evidence[:, selected] = 0
    valid_masks = scene.valid_masks.clone()
    mask_lookup = {name: index for index, name in enumerate(scene.mask_names)}
    for evidence_index in selected:
        name = scene.evidence_names[evidence_index]
        for mask_name in (f"has_evidence_{name}", f"evidence_valid_{name}"):
            mask_index = mask_lookup.get(mask_name)
            if mask_index is not None:
                valid_masks[:, mask_index] = False
    if not use_depth_stats and "has_depth_prior" in mask_lookup:
        valid_masks[:, mask_lookup["has_depth_prior"]] = False
    if not use_multiview_stats and "has_multiview" in mask_lookup:
        valid_masks[:, mask_lookup["has_multiview"]] = False
    return scene.replace(token_evidence=evidence, valid_masks=valid_masks)


def scene_to_inference_batch(
    scene: VoxelScene,
    *,
    expected_feature_names: tuple[str, ...] = (),
    use_photo_stats: bool = True,
    use_depth_stats: bool = True,
    use_multiview_stats: bool = True,
) -> SimpleNamespace:
    """Build the model's duck-typed batch contract from one exported scene."""

    scene = _filter_disabled_evidence(
        scene,
        use_photo_stats=use_photo_stats,
        use_depth_stats=use_depth_stats,
        use_multiview_stats=use_multiview_stats,
    )
    sample = make_voxel_prior_sample(
        scene,
        structured_mask=None,
        append_validity_masks=True,
        append_mask_indicators=True,
    )
    if expected_feature_names and sample.feature_names != expected_feature_names:
        missing = sorted(set(expected_feature_names) - set(sample.feature_names))
        extra = sorted(set(sample.feature_names) - set(expected_feature_names))
        raise ValueError(
            "Runtime voxel feature schema differs from checkpoint: "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )
    n = scene.num_voxels
    dtype = sample.voxel_features.dtype
    levels = scene.levels
    if n:
        level_uncertainty = (
            (levels.max() - levels).to(dtype) / (levels.max() - levels.min()).clamp_min(1).to(dtype)
        )[:, None]
    else:
        level_uncertainty = torch.empty(0, 1, device=levels.device, dtype=dtype)

    def column(
        names: tuple[str, ...], *, enabled: bool = True, default: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = _evidence_column(scene, names)
        valid = _evidence_validity(scene, names)
        if value is None or not enabled:
            return (
                torch.full(
                    (n, 1), default, device=sample.voxel_features.device, dtype=dtype
                ),
                torch.zeros(n, 1, device=sample.voxel_features.device, dtype=torch.bool),
            )
        if valid is None:
            valid = torch.isfinite(value).reshape(-1, 1)
        return value.to(sample.voxel_features), valid.to(
            device=sample.voxel_features.device, dtype=torch.bool
        )

    photo, photo_valid = column(
        ("photo_residual_mean", "photometric_residual"), enabled=use_photo_stats
    )
    depth, depth_valid = column(
        ("depth_residual", "depth_disagreement"), enabled=use_depth_stats
    )
    multiview, multiview_valid = column(
        ("multiview_reprojection_error", "reprojection_error"),
        enabled=use_multiview_stats,
    )
    visibility, visibility_valid = column(
        ("visibility_count", "num_cameras", "view_count")
    )
    if scene.metadata.get("normalization_version") is None:
        scale = float(scene.metadata.get("num_cameras", 0))
        if scale <= 0 and visibility.numel():
            scale = max(float(visibility.max()), 1.0)
        visibility = visibility / max(scale, 1.0)
    ambiguity_evidence = torch.cat(
        [
            photo,
            depth,
            multiview,
            level_uncertainty,
            visibility,
        ],
        dim=-1,
    )
    ambiguity_evidence_valid = torch.cat(
        [
            photo_valid,
            depth_valid,
            multiview_valid,
            torch.ones_like(level_uncertainty, dtype=torch.bool),
            visibility_valid,
        ],
        dim=-1,
    )
    masks = {name: value for name, value in sample.masks.items()}
    target_mask = getattr(scene, "target_grid_mask", None)
    return SimpleNamespace(
        voxel_features=sample.voxel_features,
        feature_names=sample.feature_names,
        voxel_positions=scene.vox_center,
        voxel_levels=scene.octlevel,
        voxel_sizes=scene.vox_size,
        voxel_normals=sample.voxel_normals,
        edge_index=scene.edge_index,
        edge_type=scene.resolved_edge_type(),
        edge_attr=scene.edge_attr,
        parent_index=scene.parent_index,
        coarse_index=scene.coarse_ancestor_index,
        batch_index=torch.zeros(n, dtype=torch.long, device=scene.vox_center.device),
        vox_key=scene.vox_key,
        input_grid_logits=scene.geo_grid_logits,
        target_grid_logits=scene.target_geo_grid_logits,
        target_grid_mask=target_mask,
        target_normals=scene.target_normals,
        masks=masks,
        ambiguity_evidence=ambiguity_evidence,
        ambiguity_evidence_valid=ambiguity_evidence_valid,
        scene_ids=(scene.scene_id,),
    )


class GeoSVRPriorAdapter:
    """Own a frozen cross-scene prior and apply it at configured iterations."""

    def __init__(
        self,
        loaded: LoadedPrior,
        config: Any,
        *,
        device: str | torch.device,
        evidence: EvidenceBuffer | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        validate_runtime_config(config)
        self.loaded = loaded
        self.prior = loaded.model
        self.normalizer = loaded.normalizer
        self.config = config
        self.device = torch.device(device)
        global_transformer = getattr(self.prior, "global_transformer", None)
        if global_transformer is not None:
            # The checkpoint fixes parameter shapes, but the token budget is a
            # parameter-free runtime cap and may be tuned per reconstruction.
            global_transformer.max_global_tokens = int(
                _cfg(config, "max_global_tokens", 512)
            )
        self.evidence = evidence or EvidenceBuffer(fields=loaded.evidence_names or EvidenceBuffer().fields)
        self.exporter = VoxelStateExporter(
            coarse_level_offset=int(_cfg(config, "coarse_level_offset", 3)),
            evidence=self.evidence,
        )
        self.log_path = Path(log_path) if log_path is not None else None
        self._layout_version: int | None = None
        self._last_prediction_iteration: int | None = None
        self._last_grid_delta: torch.Tensor | None = None
        self._last_grid_gate: torch.Tensor | None = None
        self._last_log_variance: torch.Tensor | None = None
        self._last_memory_mb: float | None = None
        self._historical_cuda_peak_bytes = 0
        self.last_stats: CorrectionStats | None = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        config: Any,
        *,
        device: str | torch.device = "cuda",
        evidence: EvidenceBuffer | None = None,
        log_path: str | Path | None = None,
        allow_legacy_pickle: bool = False,
    ) -> "GeoSVRPriorAdapter":
        loaded = load_prior_checkpoint(
            checkpoint,
            device=device,
            for_inference=True,
            allow_legacy_pickle=allow_legacy_pickle,
        )
        return cls(loaded, config, device=device, evidence=evidence, log_path=log_path)

    @property
    def mode(self) -> str:
        return str(_cfg(self.config, "mode", "correction"))

    @property
    def run_peak_memory_bytes(self) -> int:
        """Return the run-wide CUDA peak, including intervals we reset locally."""

        if self.device.type != "cuda":
            return 0
        current_peak = int(torch.cuda.max_memory_allocated(self.device))
        return max(self._historical_cuda_peak_bytes, current_peak)

    def register_with_model(self, model: Any) -> None:
        identity = torch.cat([model.octpath.long(), model.octlevel.long()], dim=1)
        if self.evidence.keys is None:
            self.evidence.initialize(
                identity,
                signature=getattr(model, "signature", None),
                device=identity.device,
            )
        if hasattr(model, "register_layout_change_callback"):
            model.register_layout_change_callback(self.evidence)
            model.register_layout_change_callback(self)

    def on_layout_change(self, model: Any, change: Any) -> None:
        del model
        self._layout_version = int(getattr(change, "version", 0))
        self._last_prediction_iteration = None
        self._last_grid_delta = None
        self._last_grid_gate = None
        self._last_log_variance = None
        self._last_memory_mb = None

    def is_due(self, iteration: int) -> bool:
        return bool(
            _cfg(self.config, "enabled", False)
            and int(_cfg(self.config, "start_iter", 5000)) <= iteration <= int(_cfg(self.config, "end_iter", 16000))
            and iteration % int(_cfg(self.config, "interval", 1000)) == 0
        )

    def update_evidence(self, statistics: Mapping[str, torch.Tensor]) -> None:
        aliases = {
            "view_cnt": "visibility_count",
            "min_samp_interval": "min_interval",
            "photo_residual": "photo_residual_mean",
            "reprojection_error": "multiview_reprojection_error",
            "valid_ncc_count": "ncc_valid_count",
        }
        normalized = {aliases.get(name, name): value for name, value in statistics.items()}
        self.evidence.update(normalized)

    def record_render_statistics(self, render_package: Mapping[str, Any]) -> None:
        candidates = {
            "max_w": ("max_w",),
            "mean_w": ("voxel_mean_w", "mean_w"),
            "photo_residual_mean": ("voxel_photo_residual",),
            "depth_residual": ("voxel_depth_residual",),
            "multiview_reprojection_error": ("voxel_reprojection_error",),
            "ncc_score": ("voxel_ncc",),
            "ncc_valid_count": ("voxel_ncc_valid_count",),
        }
        disabled: set[str] = set()
        if not bool(_cfg(self.config, "use_photo_stats", True)):
            disabled.add("photo_residual_mean")
        if not bool(_cfg(self.config, "use_depth_stats", True)):
            disabled.add("depth_residual")
        if not bool(_cfg(self.config, "use_multiview_stats", True)):
            disabled.update(
                {
                    "multiview_reprojection_error",
                    "ncc_score",
                    "ncc_valid_count",
                }
            )
        statistics: dict[str, torch.Tensor] = {}
        for target, names in candidates.items():
            if target in disabled:
                continue
            for name in names:
                value = render_package.get(name)
                if torch.is_tensor(value) and value.numel() == self.evidence.size:
                    statistics[target] = value.reshape(-1, 1)
                    break
        if statistics:
            self.update_evidence(statistics)

    def _predict_grid(
        self,
        model: Any,
        *,
        scene_id: str,
        iteration: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float | None]:
        if self._last_prediction_iteration == iteration:
            assert self._last_grid_delta is not None and self._last_grid_gate is not None
            assert self._last_log_variance is not None
            return (
                self._last_grid_delta,
                self._last_grid_gate,
                self._last_log_variance,
                0.0,
                self._last_memory_mb,
            )
        baseline_memory = 0
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            baseline_memory = torch.cuda.memory_allocated(self.device)
            self._historical_cuda_peak_bytes = max(
                self._historical_cuda_peak_bytes,
                int(torch.cuda.max_memory_allocated(self.device)),
            )
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        scene = self.exporter.from_model(
            model,
            scene_id=scene_id,
            iteration=iteration,
            detach_to_cpu=False,
            metadata={"num_cameras": int(_cfg(self.config, "num_cameras", 0))},
        ).clone(detach=True)
        if self.normalizer is not None:
            scene = self.normalizer(scene)
        batch = scene_to_inference_batch(
            scene,
            expected_feature_names=self.loaded.feature_names,
            use_photo_stats=bool(_cfg(self.config, "use_photo_stats", True)),
            use_depth_stats=bool(_cfg(self.config, "use_depth_stats", True)),
            use_multiview_stats=bool(
                _cfg(self.config, "use_multiview_stats", True)
            ),
        )
        batch = move_to_device(batch, self.device)
        # move_to_device intentionally leaves SimpleNamespace untouched.
        for name, value in vars(batch).items():
            if torch.is_tensor(value):
                setattr(batch, name, value.to(self.device))
            elif isinstance(value, dict):
                setattr(
                    batch,
                    name,
                    {key: item.to(self.device) if torch.is_tensor(item) else item for key, item in value.items()},
                )
        with torch.inference_mode():
            output = self.prior(batch)
        gate = output.fused_gate if output.fused_gate is not None else output.voxel_gate
        raw_delta = output.voxel_corner_delta
        log_variance = output.log_variance
        if self.normalizer is not None:
            density_std = self.normalizer.stats.density_std.to(raw_delta)
            raw_delta = raw_delta * density_std
            log_variance = log_variance + 2.0 * torch.log(density_std.clamp_min(1e-12))
        grid_delta, grid_gate, _ = prepare_grid_correction(
            raw_delta,
            gate,
            batch.vox_key,
            int(model._geo_grid_pts.shape[0]),
        )
        if grid_delta.device != model._geo_grid_pts.device:
            grid_delta = grid_delta.to(model._geo_grid_pts)
            grid_gate = grid_gate.to(model._geo_grid_pts)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_memory = torch.cuda.max_memory_allocated(self.device)
            self._historical_cuda_peak_bytes = max(
                self._historical_cuda_peak_bytes, int(peak_memory)
            )
            memory_mb = max(0, peak_memory - baseline_memory) / 1024**2
        else:
            memory_mb = None
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._last_prediction_iteration = iteration
        self._last_grid_delta = grid_delta
        self._last_grid_gate = grid_gate
        self._last_log_variance = log_variance
        self._last_memory_mb = memory_mb
        return grid_delta, grid_gate, log_variance, elapsed_ms, memory_mb

    def regularization_loss(self, model: Any, *, scene_id: str, iteration: int) -> torch.Tensor:
        if self.mode != "regularization" or not self.is_due(iteration):
            return model._geo_grid_pts.sum() * 0.0
        grid_delta, grid_gate, log_variance, elapsed_ms, memory_mb = self._predict_grid(
            model, scene_id=scene_id, iteration=iteration
        )
        loss = frozen_prior_regularization(
            model._geo_grid_pts,
            grid_delta,
            grid_gate,
            grid_delta_is_gated=True,
        )
        flat_gate = grid_gate.reshape(-1)
        flat_delta = grid_delta.abs().reshape(-1)
        changed = grid_delta.abs().reshape(grid_delta.shape[0], -1).amax(dim=1) > 1e-8
        stats = CorrectionStats(
            gate_mean=float(flat_gate.mean().detach().cpu()) if flat_gate.numel() else 0.0,
            gate_p90=(
                float(torch.quantile(flat_gate.float(), 0.9).detach().cpu())
                if flat_gate.numel()
                else 0.0
            ),
            delta_abs_mean=(
                float(flat_delta.mean().detach().cpu()) if flat_delta.numel() else 0.0
            ),
            delta_abs_max=(
                float(flat_delta.max().detach().cpu()) if flat_delta.numel() else 0.0
            ),
            changed_grid_fraction=(
                float(changed.float().mean().detach().cpu()) if changed.numel() else 0.0
            ),
            predicted_uncertainty=float(
                torch.exp(log_variance.clamp(-12, 12)).mean().detach().cpu()
            ),
            time_ms=elapsed_ms,
            memory_mb=memory_mb,
        )
        self.last_stats = stats
        self._write_log(iteration, stats)
        return float(_cfg(self.config, "regularization_weight", 0.05)) * loss

    def maybe_apply(self, model: Any, *, scene_id: str, iteration: int) -> CorrectionStats | None:
        if self.mode != "correction" or not self.is_due(iteration):
            return None
        grid_delta, grid_gate, log_variance, elapsed_ms, memory_mb = self._predict_grid(
            model, scene_id=scene_id, iteration=iteration
        )
        stats = apply_global_correction(
            model,
            grid_delta,
            grid_gate,
            step_size=float(_cfg(self.config, "step_size", 0.1)),
            max_delta=float(_cfg(self.config, "max_grid_delta", 0.5)),
            optimizer=getattr(model, "optimizer", None),
            momentum_keep=float(_cfg(self.config, "momentum_keep", 0.0)),
            grid_delta_is_gated=True,
            predicted_uncertainty=log_variance,
        )
        stats = CorrectionStats(
            **{
                **stats.__dict__,
                "time_ms": elapsed_ms,
                "memory_mb": memory_mb,
            }
        )
        self._write_log(iteration, stats)
        self.last_stats = stats
        return stats

    def export_scene(
        self,
        model: Any,
        *,
        scene_id: str,
        iteration: int,
        output_dir: str | Path,
    ) -> Path:
        destination = Path(output_dir) / f"{scene_id}_iter{iteration:06d}.pt"
        scene = self.exporter.from_model(model, scene_id=scene_id, iteration=iteration)
        scene.save(destination)
        return destination

    def _write_log(self, iteration: int, stats: CorrectionStats) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"iteration": iteration, **stats.as_log_dict()}
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
