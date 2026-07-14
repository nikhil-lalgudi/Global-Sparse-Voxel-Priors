"""Portable, deterministic, and atomic prior-training checkpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
import random
from typing import Any
import warnings

import numpy as np
import torch
from torch import Tensor, nn

from .models import GlobalSparseVoxelPrior, LocalBaseline, PerTokenMLPBaseline
from .utils import atomic_torch_save


CHECKPOINT_FORMAT = "global_sparse_voxel_prior.training_checkpoint"
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class ResumeState:
    epoch: int
    batch_in_epoch: int
    global_step: int
    best_metrics: dict[str, float]


@dataclass(frozen=True)
class LoadedPrior:
    model: nn.Module
    normalizer: Any | None
    feature_names: tuple[str, ...]
    evidence_names: tuple[str, ...]
    mask_names: tuple[str, ...]
    payload: dict[str, Any]

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model": self.payload["model"],
            "schema": self.payload["schema"],
            "config": self.payload.get("config"),
            "extra": self.payload.get("extra", {}),
        }


def capture_rng_state() -> dict[str, Any]:
    """Capture every RNG used by the training/data pipeline."""

    numpy_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": str(numpy_state[0]),
            # NumPy exposes MT19937 keys as uint32.  Older PyTorch builds can
            # neither serialize nor weights-only load that storage dtype, so
            # retain the exact values in the universally supported int64 form.
            "keys": torch.from_numpy(numpy_state[1].astype(np.int64, copy=True)),
            "position": int(numpy_state[2]),
            "has_gaussian": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": [],
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [value.cpu() for value in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    missing = [name for name in ("python", "numpy", "torch_cpu") if name not in state]
    if missing:
        raise KeyError(f"RNG state is missing required entries: {missing}")
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    if isinstance(numpy_state, Mapping):
        np.random.set_state(
            (
                str(numpy_state["bit_generator"]),
                numpy_state["keys"].detach().cpu().numpy().astype(np.uint32, copy=False),
                int(numpy_state["position"]),
                int(numpy_state["has_gaussian"]),
                float(numpy_state["cached_gaussian"]),
            )
        )
    else:  # Legacy version-one checkpoint loaded with explicit pickle opt-in.
        np.random.set_state(numpy_state)
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state.get("torch_cuda", [])
    if cuda_states and torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError(
                "checkpoint CUDA RNG count does not match the current visible device count"
            )
        torch.cuda.set_rng_state_all(cuda_states)


def _cpu_model_state(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def _normalization_state(normalization_stats: Any | None) -> dict[str, Any] | None:
    if normalization_stats is None:
        return None
    if hasattr(normalization_stats, "state_dict"):
        try:
            return dict(normalization_stats.state_dict(cpu=True))
        except TypeError:
            return dict(normalization_stats.state_dict())
    if isinstance(normalization_stats, Mapping):
        return dict(normalization_stats)
    raise TypeError("normalization_stats must be a mapping or expose state_dict()")


def _plain_config(config: Any | None) -> dict[str, Any] | None:
    if config is None:
        return None
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError("config must be a mapping or dataclass-like object")


def build_checkpoint(
    *,
    model: nn.Module,
    model_kind: str,
    model_kwargs: Mapping[str, Any],
    input_dim: int,
    feature_names: Sequence[str],
    evidence_names: Sequence[str] = (),
    mask_names: Sequence[str] = (),
    normalization_stats: Any | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    epoch: int = 0,
    batch_in_epoch: int = 0,
    global_step: int = 0,
    best_metrics: Mapping[str, float] | None = None,
    config: Any | None = None,
    data_generator: torch.Generator | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the complete state needed for inference and exact continuation."""

    if model_kind not in {"global", "local", "mlp"}:
        raise ValueError("model_kind must be 'global', 'local', or 'mlp'")
    if input_dim <= 0:
        raise ValueError("input_dim must be positive")
    ordered_features = tuple(str(name) for name in feature_names)
    if ordered_features and len(ordered_features) != input_dim:
        raise ValueError(
            f"feature_names has width {len(ordered_features)} but input_dim is {input_dim}"
        )
    if epoch < 0 or batch_in_epoch < 0 or global_step < 0:
        raise ValueError("epoch, batch_in_epoch, and global_step must be non-negative")
    generator_state = data_generator.get_state().cpu() if data_generator is not None else None
    return {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "model": {
            "kind": model_kind,
            "constructor_kwargs": dict(model_kwargs),
            "state_dict": _cpu_model_state(model),
        },
        "schema": {
            "input_dim": int(input_dim),
            "feature_names": list(ordered_features),
            "evidence_names": [str(name) for name in evidence_names],
            "mask_names": [str(name) for name in mask_names],
        },
        "normalization": _normalization_state(normalization_stats),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "training": {
            "epoch": int(epoch),
            "batch_in_epoch": int(batch_in_epoch),
            "global_step": int(global_step),
            "best_metrics": {str(key): float(value) for key, value in (best_metrics or {}).items()},
            "data_generator_state": generator_state,
        },
        "rng_state": capture_rng_state(),
        "config": _plain_config(config),
        "extra": dict(extra or {}),
    }


def save_checkpoint(path: str | Path, **kwargs: Any) -> Path:
    destination = Path(path)
    atomic_torch_save(build_checkpoint(**kwargs), destination)
    return destination


def load_checkpoint_payload(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    allow_legacy_pickle: bool = False,
) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {source}")
    try:
        payload = torch.load(source, map_location=map_location, weights_only=True)
    except TypeError:  # PyTorch 1.13 in the original GeoSVR environment.
        warnings.warn(
            "This PyTorch version has no weights-only loader; only load locally "
            "produced prior checkpoints.",
            RuntimeWarning,
            stacklevel=2,
        )
        payload = torch.load(source, map_location=map_location)
    except Exception as error:
        if not allow_legacy_pickle:
            raise ValueError(
                "checkpoint is not compatible with safe weights-only loading; "
                "only for a trusted legacy artifact, retry with allow_legacy_pickle=True"
            ) from error
        warnings.warn(
            "Loading a trusted legacy checkpoint with Python pickle enabled.",
            RuntimeWarning,
            stacklevel=2,
        )
        payload = torch.load(source, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("checkpoint root must be a dictionary")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format in {source}")
    if int(payload.get("version", -1)) != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint version in {source}")
    for key in ("model", "schema", "training", "rng_state"):
        if key not in payload:
            raise KeyError(f"checkpoint is missing required field {key!r}")
    return payload


def instantiate_checkpoint_model(
    payload_or_path: Mapping[str, Any] | str | Path,
    *,
    device: str | torch.device = "cpu",
    strict: bool = True,
    allow_legacy_pickle: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    payload = (
        load_checkpoint_payload(
            payload_or_path,
            map_location=device,
            allow_legacy_pickle=allow_legacy_pickle,
        )
        if isinstance(payload_or_path, (str, Path))
        else dict(payload_or_path)
    )
    model_state = payload["model"]
    kind = model_state["kind"]
    constructors: dict[str, type[nn.Module]] = {
        "global": GlobalSparseVoxelPrior,
        "local": LocalBaseline,
        "mlp": PerTokenMLPBaseline,
    }
    if kind not in constructors:
        raise ValueError(f"checkpoint has unknown model kind {kind!r}")
    kwargs = dict(model_state["constructor_kwargs"])
    schema_input_dim = int(payload["schema"]["input_dim"])
    if "input_dim" in kwargs and int(kwargs["input_dim"]) != schema_input_dim:
        raise ValueError("checkpoint model input_dim disagrees with its feature schema")
    kwargs["input_dim"] = schema_input_dim
    model = constructors[kind](**kwargs).to(device)
    model.load_state_dict(model_state["state_dict"], strict=strict)
    return model, payload


def restore_training_state(
    payload: Mapping[str, Any],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    data_generator: torch.Generator | None = None,
    restore_rng: bool = True,
) -> ResumeState:
    """Restore optimizer/runtime state after the caller has built the model."""

    if optimizer is not None:
        state = payload.get("optimizer_state_dict")
        if state is None:
            raise KeyError("checkpoint does not contain optimizer state")
        optimizer.load_state_dict(state)
    if scheduler is not None:
        state = payload.get("scheduler_state_dict")
        if state is None:
            raise KeyError("checkpoint does not contain scheduler state")
        scheduler.load_state_dict(state)
    if scaler is not None:
        state = payload.get("scaler_state_dict")
        if state is not None:
            scaler.load_state_dict(state)
    training = payload["training"]
    generator_state = training.get("data_generator_state")
    if data_generator is not None and generator_state is not None:
        data_generator.set_state(generator_state.cpu())
    if restore_rng:
        restore_rng_state(payload["rng_state"])
    return ResumeState(
        epoch=int(training.get("epoch", 0)),
        batch_in_epoch=int(training.get("batch_in_epoch", 0)),
        global_step=int(training.get("global_step", 0)),
        best_metrics={
            str(key): float(value) for key, value in training.get("best_metrics", {}).items()
        },
    )


def normalization_from_checkpoint(payload: Mapping[str, Any]) -> Any | None:
    state = payload.get("normalization")
    if state is None:
        return None
    from .data.normalization import SceneNormalizationStats

    return SceneNormalizationStats.from_state_dict(state)


def load_prior_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    for_inference: bool = True,
    allow_legacy_pickle: bool = False,
) -> LoadedPrior:
    """Load the complete inference bundle consumed by the GeoSVR adapter."""

    model, payload = instantiate_checkpoint_model(
        path,
        device=device,
        allow_legacy_pickle=allow_legacy_pickle,
    )
    stats = normalization_from_checkpoint(payload)
    if for_inference:
        model.eval()
        model.requires_grad_(False)
    normalizer = None
    if stats is not None:
        from .data.normalization import SceneNormalizer

        normalizer = SceneNormalizer(stats)
    schema = payload["schema"]
    return LoadedPrior(
        model=model,
        normalizer=normalizer,
        feature_names=tuple(schema.get("feature_names", ())),
        evidence_names=tuple(schema.get("evidence_names", ())),
        mask_names=tuple(schema.get("mask_names", ())),
        payload=payload,
    )


__all__ = [
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_VERSION",
    "LoadedPrior",
    "ResumeState",
    "build_checkpoint",
    "capture_rng_state",
    "instantiate_checkpoint_model",
    "load_checkpoint_payload",
    "load_prior_checkpoint",
    "normalization_from_checkpoint",
    "restore_rng_state",
    "restore_training_state",
    "save_checkpoint",
]
