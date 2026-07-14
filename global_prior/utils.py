"""Small utilities shared by training, evaluation, and command-line tools."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if hasattr(value, "to"):
        return value.to(device)
    return value


def atomic_torch_save(payload: Any, destination: str | Path) -> None:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=destination.name, suffix=".tmp", dir=destination.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json_dump(payload: Any, destination: str | Path) -> None:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=destination.name,
        suffix=".tmp",
        dir=destination.parent,
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(destination)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(root: str | Path = ".") -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


@dataclass
class RunManifest:
    name: str
    seed: int
    config: Mapping[str, Any]
    command: list[str]
    started_at_utc: str
    git_revision: str | None
    torch_version: str
    device: str
    metadata: dict[str, Any]

    @classmethod
    def create(
        cls,
        *,
        name: str,
        seed: int,
        config: Mapping[str, Any],
        command: list[str],
        device: torch.device,
        metadata: Mapping[str, Any] | None = None,
    ) -> "RunManifest":
        return cls(
            name=name,
            seed=seed,
            config=config,
            command=command,
            started_at_utc=datetime.now(timezone.utc).isoformat(),
            git_revision=git_revision(),
            torch_version=torch.__version__,
            device=str(device),
            metadata=dict(metadata or {}),
        )

    def write(self, path: str | Path) -> None:
        atomic_json_dump(asdict(self), path)


class MetricTracker:
    def __init__(self) -> None:
        self._totals: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, metrics: Mapping[str, float | torch.Tensor], weight: int = 1) -> None:
        for name, value in metrics.items():
            number = float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
            self._totals[name] = self._totals.get(name, 0.0) + number * weight
            self._counts[name] = self._counts.get(name, 0) + weight

    def compute(self) -> dict[str, float]:
        return {
            name: self._totals[name] / max(self._counts[name], 1)
            for name in sorted(self._totals)
        }
