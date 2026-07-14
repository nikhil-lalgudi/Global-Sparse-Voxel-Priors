"""Typed, versioned representation of an exported sparse-voxel scene.

The on-disk representation is deliberately a dictionary of tensors and simple
Python values instead of a pickled dataclass.  This keeps files compatible with
``torch.load(..., weights_only=True)`` and makes schema validation happen at the
boundary where malformed exports are easiest to diagnose.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import os
from pathlib import Path
import tempfile
from typing import Any, ClassVar, Mapping

import torch
from torch import Tensor


SCENE_FORMAT_NAME = "global_sparse_voxel_prior.scene"
SCENE_FORMAT_VERSION = 1


def _shape(tensor: Tensor) -> tuple[int, ...]:
    return tuple(int(value) for value in tensor.shape)


def _require_tensor(name: str, value: Any) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _require_shape(name: str, value: Tensor, expected: tuple[int | None, ...]) -> None:
    if value.ndim != len(expected):
        raise ValueError(f"{name} must have {len(expected)} dimensions, got {_shape(value)}")
    for actual, wanted in zip(value.shape, expected, strict=True):
        if wanted is not None and actual != wanted:
            raise ValueError(f"{name} must have shape {expected}, got {_shape(value)}")


def _require_integer(name: str, value: Tensor) -> None:
    if value.dtype not in {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }:
        raise TypeError(f"{name} must use an integer dtype, got {value.dtype}")


def _require_floating(name: str, value: Tensor) -> None:
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating dtype, got {value.dtype}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains NaN or infinity")


def _column(tensor: Tensor, name: str) -> Tensor:
    """Canonicalize ``[N]`` scalar fields to the exported ``[N, 1]`` shape."""

    _require_tensor(name, tensor)
    if tensor.ndim == 1:
        return tensor.unsqueeze(-1)
    return tensor


@dataclass
class VoxelScene:
    """One adaptive sparse-octree checkpoint and its optional clean targets.

    The first twenty fields are the required Section 13 export schema.  The
    optional trailing fields are forward-compatible inputs needed to preserve
    analytic normals, explicit edge types, and column names without encoding
    those details in positional conventions.
    """

    scene_id: str
    iteration: int
    scene_center: Tensor
    scene_extent: Tensor
    octpath: Tensor
    octlevel: Tensor
    vox_center: Tensor
    vox_size: Tensor
    vox_key: Tensor
    grid_pts_key: Tensor
    geo_grid_logits: Tensor
    sh0: Tensor
    sh_summary: Tensor
    token_evidence: Tensor
    valid_masks: Tensor
    parent_index: Tensor
    coarse_ancestor_index: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    target_geo_grid_logits: Tensor | None = None
    target_normals: Tensor | None = None
    target_grid_mask: Tensor | None = None
    voxel_normals: Tensor | None = None
    edge_type: Tensor | None = None
    evidence_names: tuple[str, ...] = ()
    mask_names: tuple[str, ...] = ()
    metadata: dict[str, Any] | None = None

    FORMAT_NAME: ClassVar[str] = SCENE_FORMAT_NAME
    FORMAT_VERSION: ClassVar[int] = SCENE_FORMAT_VERSION

    def __post_init__(self) -> None:
        # Keep a single canonical representation.  This also makes collation
        # independent of whether exporters naturally produced [N] or [N, 1].
        self.scene_extent = self.scene_extent.reshape(1)
        self.octpath = _column(self.octpath, "octpath")
        self.octlevel = _column(self.octlevel, "octlevel")
        self.vox_size = _column(self.vox_size, "vox_size")
        self.geo_grid_logits = _column(self.geo_grid_logits, "geo_grid_logits")
        if self.target_geo_grid_logits is not None:
            self.target_geo_grid_logits = _column(
                self.target_geo_grid_logits, "target_geo_grid_logits"
            )
        if self.target_grid_mask is not None:
            self.target_grid_mask = _column(self.target_grid_mask, "target_grid_mask").bool()
        self.parent_index = self.parent_index.reshape(-1)
        self.coarse_ancestor_index = self.coarse_ancestor_index.reshape(-1)
        if self.edge_type is not None:
            self.edge_type = self.edge_type.reshape(-1)
        self.evidence_names = tuple(self.evidence_names)
        self.mask_names = tuple(self.mask_names)
        self.metadata = dict(self.metadata or {})
        self.validate()

    @property
    def num_voxels(self) -> int:
        return int(self.vox_center.shape[0])

    @property
    def num_grid_points(self) -> int:
        return int(self.geo_grid_logits.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def levels(self) -> Tensor:
        """One-dimensional view of octree levels."""

        return self.octlevel[:, 0]

    @property
    def paths(self) -> Tensor:
        """One-dimensional view of encoded octree paths."""

        return self.octpath[:, 0]

    def evidence_column(self, name: str) -> Tensor | None:
        """Return a named evidence column, or ``None`` if it was not exported."""

        try:
            index = self.evidence_names.index(name)
        except ValueError:
            return None
        return self.token_evidence[:, index]

    def mask_column(self, name: str) -> Tensor | None:
        """Return a named validity mask, or ``None`` if it was not exported."""

        try:
            index = self.mask_names.index(name)
        except ValueError:
            return None
        return self.valid_masks[:, index].bool()

    def resolved_edge_type(self) -> Tensor:
        """Resolve edge types from the explicit vector or legacy edge_attr column."""

        if self.edge_type is not None:
            return self.edge_type.to(dtype=torch.long)
        if self.edge_attr.shape[1] == 0:
            return torch.zeros(self.num_edges, dtype=torch.long, device=self.edge_index.device)
        first = self.edge_attr[:, 0]
        rounded = first.round()
        if not bool(torch.allclose(first, rounded)):
            raise ValueError("edge_attr[:, 0] is not integral and cannot encode edge types")
        return rounded.to(dtype=torch.long)

    def validate(self) -> "VoxelScene":
        """Validate tensor ranks, lengths, indices, values, and schema metadata."""

        if not isinstance(self.scene_id, str) or not self.scene_id.strip():
            raise ValueError("scene_id must be a non-empty string")
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int):
            raise TypeError("iteration must be an integer")
        if self.iteration < 0:
            raise ValueError("iteration must be non-negative")

        tensor_fields = (
            "scene_center",
            "scene_extent",
            "octpath",
            "octlevel",
            "vox_center",
            "vox_size",
            "vox_key",
            "grid_pts_key",
            "geo_grid_logits",
            "sh0",
            "sh_summary",
            "token_evidence",
            "valid_masks",
            "parent_index",
            "coarse_ancestor_index",
            "edge_index",
            "edge_attr",
        )
        for name in tensor_fields:
            _require_tensor(name, getattr(self, name))

        _require_shape("scene_center", self.scene_center, (3,))
        _require_shape("scene_extent", self.scene_extent, (1,))
        _require_floating("scene_center", self.scene_center)
        _require_floating("scene_extent", self.scene_extent)
        if float(self.scene_extent.item()) <= 0:
            raise ValueError("scene_extent must be finite and positive")

        n = self.num_voxels
        k = self.num_grid_points
        _require_shape("octpath", self.octpath, (n, 1))
        _require_shape("octlevel", self.octlevel, (n, 1))
        _require_shape("vox_center", self.vox_center, (n, 3))
        _require_shape("vox_size", self.vox_size, (n, 1))
        _require_shape("vox_key", self.vox_key, (n, 8))
        if self.grid_pts_key.ndim < 1 or self.grid_pts_key.shape[0] != k:
            raise ValueError(
                f"grid_pts_key first dimension must equal K={k}, got {_shape(self.grid_pts_key)}"
            )
        _require_shape("geo_grid_logits", self.geo_grid_logits, (k, 1))
        _require_shape("sh0", self.sh0, (n, 3))
        if self.sh_summary.ndim != 2 or self.sh_summary.shape[0] != n:
            raise ValueError(f"sh_summary must have shape [N, D_sh], got {_shape(self.sh_summary)}")
        if self.token_evidence.ndim != 2 or self.token_evidence.shape[0] != n:
            raise ValueError(
                f"token_evidence must have shape [N, D_e], got {_shape(self.token_evidence)}"
            )
        if self.valid_masks.ndim != 2 or self.valid_masks.shape[0] != n:
            raise ValueError(f"valid_masks must have shape [N, D_m], got {_shape(self.valid_masks)}")
        _require_shape("parent_index", self.parent_index, (n,))
        _require_shape("coarse_ancestor_index", self.coarse_ancestor_index, (n,))
        _require_shape("edge_index", self.edge_index, (2, None))
        if self.edge_attr.ndim != 2 or self.edge_attr.shape[0] != self.num_edges:
            raise ValueError(f"edge_attr must have shape [E, D_r], got {_shape(self.edge_attr)}")

        for name in (
            "octpath",
            "octlevel",
            "vox_key",
            "grid_pts_key",
            "parent_index",
            "coarse_ancestor_index",
            "edge_index",
        ):
            _require_integer(name, getattr(self, name))
        for name in (
            "vox_center",
            "vox_size",
            "geo_grid_logits",
            "sh0",
            "sh_summary",
            "token_evidence",
            "edge_attr",
        ):
            _require_floating(name, getattr(self, name))
        if self.octlevel.numel() and bool(((self.octlevel < 1) | (self.octlevel > 16)).any()):
            raise ValueError("GeoSVR octlevel values must lie in [1, 16]")
        if bool((self.vox_size <= 0).any()):
            raise ValueError("vox_size must be positive")
        if n and k == 0:
            raise ValueError("a non-empty voxel scene must contain grid points")
        if self.vox_key.numel() and (
            int(self.vox_key.min()) < 0 or int(self.vox_key.max()) >= k
        ):
            raise IndexError(f"vox_key values must lie in [0, {k})")
        if self.parent_index.numel() and (
            int(self.parent_index.min()) < -1 or int(self.parent_index.max()) >= n
        ):
            raise IndexError(f"parent_index values must lie in [-1, {n})")
        if self.coarse_ancestor_index.numel() and int(self.coarse_ancestor_index.min()) < -1:
            raise IndexError("coarse_ancestor_index values must be -1 or non-negative")
        if self.edge_index.numel() and (
            int(self.edge_index.min()) < 0 or int(self.edge_index.max()) >= n
        ):
            raise IndexError(f"edge_index values must lie in [0, {n})")

        if self.target_geo_grid_logits is not None:
            _require_tensor("target_geo_grid_logits", self.target_geo_grid_logits)
            _require_shape("target_geo_grid_logits", self.target_geo_grid_logits, (k, 1))
            _require_floating("target_geo_grid_logits", self.target_geo_grid_logits)
        if self.target_normals is not None:
            _require_tensor("target_normals", self.target_normals)
            _require_shape("target_normals", self.target_normals, (n, 3))
            _require_floating("target_normals", self.target_normals)
        if self.target_grid_mask is not None:
            _require_tensor("target_grid_mask", self.target_grid_mask)
            _require_shape("target_grid_mask", self.target_grid_mask, (k, 1))
        if self.voxel_normals is not None:
            _require_tensor("voxel_normals", self.voxel_normals)
            _require_shape("voxel_normals", self.voxel_normals, (n, 3))
            _require_floating("voxel_normals", self.voxel_normals)
        if self.edge_type is not None:
            _require_tensor("edge_type", self.edge_type)
            _require_shape("edge_type", self.edge_type, (self.num_edges,))
            _require_integer("edge_type", self.edge_type)
            if self.edge_type.numel() and int(self.edge_type.min()) < 0:
                raise ValueError("edge_type cannot be negative")

        if self.evidence_names and len(self.evidence_names) != self.token_evidence.shape[1]:
            raise ValueError("evidence_names length must equal token_evidence width")
        if self.mask_names and len(self.mask_names) != self.valid_masks.shape[1]:
            raise ValueError("mask_names length must equal valid_masks width")
        if len(set(self.evidence_names)) != len(self.evidence_names):
            raise ValueError("evidence_names must be unique")
        if len(set(self.mask_names)) != len(self.mask_names):
            raise ValueError("mask_names must be unique")
        return self

    def replace(self, **changes: Any) -> "VoxelScene":
        """Return a validated copy with selected fields replaced."""

        return replace(self, **changes)

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> "VoxelScene":
        """Return a copy with every tensor moved to ``device``."""

        updates: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                updates[field.name] = value.to(device=device, non_blocking=non_blocking)
        return replace(self, **updates)

    def cpu(self) -> "VoxelScene":
        return self.to("cpu")

    def clone(self, *, detach: bool = False) -> "VoxelScene":
        """Deep-clone all tensors and shallow-copy serializable metadata."""

        updates: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                value = value.detach() if detach else value
                updates[field.name] = value.clone()
        updates["metadata"] = dict(self.metadata or {})
        return replace(self, **updates)

    def to_dict(self, *, cpu: bool = False) -> dict[str, Any]:
        """Create the safe, versioned payload written by :meth:`save`."""

        payload: dict[str, Any] = {
            "format": self.FORMAT_NAME,
            "version": self.FORMAT_VERSION,
        }
        for field in fields(self):
            value = getattr(self, field.name)
            if cpu and isinstance(value, Tensor):
                value = value.detach().cpu()
            elif isinstance(value, Tensor):
                value = value.detach()
            if isinstance(value, tuple):
                value = list(value)
            payload[field.name] = value
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "VoxelScene":
        """Construct and validate a scene from a versioned or legacy mapping."""

        if not isinstance(payload, Mapping):
            raise TypeError("scene payload must be a mapping")
        format_name = payload.get("format", cls.FORMAT_NAME)
        if format_name != cls.FORMAT_NAME:
            raise ValueError(f"unsupported scene format {format_name!r}")
        version = int(payload.get("version", 0))
        if version not in (0, cls.FORMAT_VERSION):
            raise ValueError(
                f"unsupported scene schema version {version}; expected {cls.FORMAT_VERSION}"
            )
        known = {field.name for field in fields(cls)}
        values = {key: value for key, value in payload.items() if key in known}
        required = {
            field.name
            for field in fields(cls)
            if field.default is field.default_factory  # both are dataclasses.MISSING
        }
        # The identity comparison trick above is intentionally avoided below in
        # favor of letting the dataclass constructor provide precise missing-key
        # errors; retain ``required`` only to keep static analyzers honest.
        del required
        return cls(**values)

    def save(self, path: str | os.PathLike[str], *, cpu: bool = True, atomic: bool = True) -> Path:
        """Serialize to a ``.pt``/``.pth`` file, atomically by default."""

        destination = Path(path)
        if destination.suffix.lower() not in {".pt", ".pth"}:
            raise ValueError("VoxelScene.save currently supports .pt and .pth files")
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict(cpu=cpu)
        if not atomic:
            torch.save(payload, destination)
            return destination
        handle, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.close(handle)
        temporary = Path(temporary_name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        map_location: str | torch.device | None = "cpu",
    ) -> "VoxelScene":
        """Load a scene with PyTorch's restricted weights-only unpickler."""

        source = Path(path)
        try:
            payload = torch.load(source, map_location=map_location, weights_only=True)
        except TypeError:  # PyTorch < 2.0 compatibility.
            payload = torch.load(source, map_location=map_location)
        return cls.from_dict(payload)


def save_voxel_scene(
    scene: VoxelScene,
    path: str | os.PathLike[str],
    *,
    cpu: bool = True,
    atomic: bool = True,
) -> Path:
    """Functional wrapper around :meth:`VoxelScene.save`."""

    return scene.save(path, cpu=cpu, atomic=atomic)


def load_voxel_scene(
    path: str | os.PathLike[str],
    *,
    map_location: str | torch.device | None = "cpu",
) -> VoxelScene:
    """Functional wrapper around :meth:`VoxelScene.load`."""

    return VoxelScene.load(path, map_location=map_location)
