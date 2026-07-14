"""Persistent per-voxel EMA statistics across adaptive octree layouts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import torch


DEFAULT_EVIDENCE_FIELDS = (
    "max_w",
    "mean_w",
    "min_interval",
    "visibility_count",
    "subdivision_priority",
    "photo_residual_mean",
    "photo_residual_variance",
    "depth_residual",
    "multiview_reprojection_error",
    "ncc_valid_count",
    "ncc_score",
    "recently_subdivided",
)


def _row_key(row: torch.Tensor) -> tuple[int, ...]:
    return tuple(int(value) for value in row.detach().cpu().reshape(-1).tolist())


@dataclass
class EvidenceBuffer:
    fields: tuple[str, ...] = DEFAULT_EVIDENCE_FIELDS
    momentum: float = 0.95
    keys: torch.Tensor | None = None
    values: dict[str, torch.Tensor] = field(default_factory=dict)
    valid: dict[str, torch.Tensor] = field(default_factory=dict)
    signature: object | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("EMA momentum must lie in [0, 1)")

    @property
    def size(self) -> int:
        return 0 if self.keys is None else int(self.keys.shape[0])

    def initialize(
        self,
        keys: torch.Tensor,
        *,
        signature: object | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if keys.ndim == 1:
            keys = keys[:, None]
        destination = torch.device(device) if device is not None else keys.device
        self.keys = keys.detach().clone().to(destination)
        # Allocate observation columns lazily.  At GeoSVR scale, eagerly
        # materializing twelve float and twelve bool tensors can consume
        # hundreds of megabytes even though most renderers expose only max_w.
        self.values = {}
        self.valid = {}
        self.signature = signature

    def _ensure_field(self, name: str) -> None:
        if self.keys is None:
            raise RuntimeError("EvidenceBuffer must be initialized before use")
        if name not in self.fields:
            raise KeyError(name)
        if name not in self.values:
            self.values[name] = torch.zeros(
                self.size, 1, device=self.keys.device, dtype=torch.float32
            )
            self.valid[name] = torch.zeros(
                self.size, 1, device=self.keys.device, dtype=torch.bool
            )

    def field_value(self, name: str) -> torch.Tensor:
        if self.keys is None:
            raise RuntimeError("EvidenceBuffer must be initialized before use")
        if name not in self.fields:
            raise KeyError(name)
        return self.values.get(
            name,
            torch.zeros(self.size, 1, device=self.keys.device, dtype=torch.float32),
        )

    def field_valid(self, name: str) -> torch.Tensor:
        if self.keys is None:
            raise RuntimeError("EvidenceBuffer must be initialized before use")
        if name not in self.fields:
            raise KeyError(name)
        return self.valid.get(
            name,
            torch.zeros(self.size, 1, device=self.keys.device, dtype=torch.bool),
        )

    def update(
        self,
        statistics: Mapping[str, torch.Tensor],
        *,
        indices: torch.Tensor | None = None,
        momentum: float | None = None,
    ) -> None:
        if self.keys is None:
            raise RuntimeError("EvidenceBuffer must be initialized before update")
        keep = self.momentum if momentum is None else momentum
        if not 0.0 <= keep < 1.0:
            raise ValueError("momentum must lie in [0, 1)")
        if indices is None:
            indices = torch.arange(self.size, device=self.keys.device)
        indices = indices.to(self.keys.device).long()
        for name, raw in statistics.items():
            if name not in self.fields:
                continue
            self._ensure_field(name)
            observed = raw.detach().to(device=self.keys.device, dtype=torch.float32).reshape(-1, 1)
            if observed.shape[0] != indices.numel():
                raise ValueError(f"Statistic {name!r} does not match selected indices")
            was_valid = self.valid[name][indices]
            prior = self.values[name][indices]
            finite = torch.isfinite(observed)
            safe_observed = torch.where(finite, observed, torch.zeros_like(observed))
            blended = torch.where(
                was_valid,
                keep * prior + (1.0 - keep) * safe_observed,
                safe_observed,
            )
            self.values[name][indices] = torch.where(finite, blended, prior)
            # A missing observation does not erase a valid historical EMA.
            self.valid[name][indices] = was_valid | finite

    def on_layout_change(
        self,
        new_keys: torch.Tensor,
        *,
        parent_index: torch.Tensor | None = None,
        signature: object | None = None,
    ) -> int:
        """Remap exact identities and initialize unmatched children from parents."""

        if new_keys.ndim == 1:
            new_keys = new_keys[:, None]
        if self.keys is None:
            self.initialize(new_keys, signature=signature)
            return 0
        old_keys = self.keys
        old_values = self.values
        old_valid = self.valid
        old_map = {_row_key(row): index for index, row in enumerate(old_keys)}
        device = old_keys.device
        new_keys = new_keys.to(device)
        self.initialize(new_keys, signature=signature, device=device)
        for name in old_values:
            self._ensure_field(name)
        matched = 0
        unmatched: list[int] = []
        for new_index, row in enumerate(new_keys):
            old_index = old_map.get(_row_key(row))
            if old_index is None:
                unmatched.append(new_index)
                continue
            matched += 1
            for name in old_values:
                self.values[name][new_index] = old_values[name][old_index]
                self.valid[name][new_index] = old_valid[name][old_index]
        if parent_index is not None:
            parent_index = parent_index.to(device).long().reshape(-1)
            if parent_index.numel() != self.size:
                raise ValueError("parent_index must have one entry per new voxel")
            for new_index in unmatched:
                parent = int(parent_index[new_index])
                if 0 <= parent < self.size:
                    for name in old_values:
                        self.values[name][new_index] = self.values[name][parent]
                        self.valid[name][new_index] = self.valid[name][parent]
                    if "recently_subdivided" in self.fields:
                        self._ensure_field("recently_subdivided")
                        self.values["recently_subdivided"][new_index] = 1.0
                        self.valid["recently_subdivided"][new_index] = True
        return matched

    def tensor(self, selected_fields: Iterable[str] | None = None) -> torch.Tensor:
        names = tuple(selected_fields or self.fields)
        missing = [name for name in names if name not in self.fields]
        if missing:
            raise KeyError(f"Unknown evidence fields: {missing}")
        if not names:
            return torch.empty(self.size, 0, device=self.keys.device if self.keys is not None else None)
        return torch.cat([self.field_value(name) for name in names], dim=-1)

    def validity_tensor(self, selected_fields: Iterable[str] | None = None) -> torch.Tensor:
        names = tuple(selected_fields or self.fields)
        missing = [name for name in names if name not in self.fields]
        if missing:
            raise KeyError(f"Unknown evidence fields: {missing}")
        if not names:
            return torch.empty(self.size, 0, dtype=torch.bool)
        return torch.cat([self.field_valid(name) for name in names], dim=-1)

    def state_dict(self, *, cpu: bool = False) -> dict[str, object]:
        def stored(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            value = value.detach()
            return value.cpu() if cpu else value

        return {
            "fields": self.fields,
            "momentum": self.momentum,
            "keys": stored(self.keys),
            "values": {name: stored(value) for name, value in self.values.items()},
            "valid": {name: stored(value) for name, value in self.valid.items()},
            "signature": self.signature,
        }

    def save(self, path: str | Path) -> Path:
        """Atomically save a CPU sidecar alongside a GeoSVR checkpoint."""

        from global_prior.utils import atomic_torch_save

        destination = Path(path)
        atomic_torch_save(self.state_dict(cpu=True), destination)
        return destination

    def load(self, path: str | Path, *, device: torch.device | str | None = None) -> None:
        """Restore a weights-only evidence sidecar onto ``device``."""

        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(source)
        map_location = device if device is not None else "cpu"
        try:
            state = torch.load(source, map_location=map_location, weights_only=True)
        except TypeError:  # PyTorch 1.13 used by the original GeoSVR environment.
            state = torch.load(source, map_location=map_location)
        if not isinstance(state, Mapping):
            raise TypeError("evidence sidecar root must be a mapping")
        self.load_state_dict(state)

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.fields = tuple(state["fields"])
        self.momentum = float(state["momentum"])
        self.keys = state["keys"]  # type: ignore[assignment]
        self.values = dict(state["values"])  # type: ignore[arg-type]
        self.valid = dict(state["valid"])  # type: ignore[arg-type]
        self.signature = state.get("signature")
        if self.keys is None:
            raise ValueError("evidence state must contain identity keys")
        if self.keys.ndim != 2:
            raise ValueError("evidence identity keys must have shape [N, D]")
        unknown = (set(self.values) | set(self.valid)) - set(self.fields)
        if unknown:
            raise KeyError(f"evidence state has unknown fields: {sorted(unknown)}")
        if set(self.values) != set(self.valid):
            raise KeyError("evidence value and validity fields do not match")
        for name in self.values:
            if self.values[name].shape != (self.size, 1):
                raise ValueError(f"evidence values for {name!r} have an invalid shape")
            if self.valid[name].shape != (self.size, 1):
                raise ValueError(f"evidence validity for {name!r} has an invalid shape")
