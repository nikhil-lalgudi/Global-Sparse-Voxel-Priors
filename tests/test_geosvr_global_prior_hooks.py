"""CPU-only contracts for the small GeoSVR/global-prior integration surface."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


def _load_adaptive(monkeypatch):
    """Load the mixin without importing GeoSVR's compiled CUDA extension."""
    import src.utils

    activation = ModuleType("src.utils.activation_utils")
    octree = ModuleType("src.utils.octree_utils")
    monkeypatch.setitem(sys.modules, activation.__name__, activation)
    monkeypatch.setitem(sys.modules, octree.__name__, octree)
    monkeypatch.setattr(src.utils, "activation_utils", activation, raising=False)
    monkeypatch.setattr(src.utils, "octree_utils", octree, raising=False)

    name = "_cpu_test_geosvr_adaptive"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "src" / "sparse_voxel_gears" / "adaptive.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _subdivision_change(module):
    # Old rows 0 and 2 survive; old row 1 becomes eight child rows.
    kept = torch.tensor([0, 2])
    parent = torch.tensor([1]).repeat_interleave(8)
    new_to_old = torch.cat([kept, parent])
    child = torch.tensor([False, False] + [True] * 8)
    return module.LayoutChangeInfo(
        operation="subdivide",
        version=1,
        old_signature=(3, 3),
        new_signature=(10, 4),
        old_octpath=torch.tensor([[10], [20], [30]]),
        old_octlevel=torch.tensor([[2], [2], [2]], dtype=torch.int8),
        new_octpath=torch.tensor([[10], [30], *[[20 + i] for i in range(8)]]),
        new_octlevel=torch.tensor([[2], [2], *[[3] for _ in range(8)]], dtype=torch.int8),
        old_grid_pts_key=torch.tensor([[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
        new_grid_pts_key=torch.tensor(
            [[0, 0, 0], [2, 0, 0], [3, 0, 0], [1, 0, 0]]),
        kept_old_indices=kept,
        subdivided_old_indices=torch.tensor([1]),
        old_to_new_voxel=torch.tensor([0, -1, 1]),
        new_to_old_voxel=new_to_old,
        exact_new_to_old_voxel=torch.tensor([0, 2] + [-1] * 8),
        new_voxel_is_child=child,
        optimizer_renewed=True,
    )


def test_layout_change_maps_evidence_and_grid_identity_on_cpu(monkeypatch):
    module = _load_adaptive(monkeypatch)
    change = _subdivision_change(module)

    evidence = torch.tensor([[1.0], [5.0], [9.0]])
    transferred = change.transfer_voxel_tensor(evidence)
    assert transferred[:2, 0].tolist() == [1.0, 9.0]
    assert transferred[2:, 0].tolist() == [5.0] * 8

    exact_only = change.transfer_voxel_tensor(
        evidence, inherit_children=False, fill_value=-1.0)
    assert exact_only[:, 0].tolist() == [1.0, 9.0] + [-1.0] * 8
    new_to_old_grid, old_to_new_grid = change.grid_index_mappings()
    assert new_to_old_grid.tolist() == [0, 2, -1, 1]
    assert old_to_new_grid.tolist() == [0, 3, 1]


def test_registered_evidence_buffer_inherits_parent_and_caches_are_invalidated(monkeypatch):
    module = _load_adaptive(monkeypatch)
    from global_prior.integration.evidence import EvidenceBuffer

    change = _subdivision_change(module)
    evidence = EvidenceBuffer(fields=("max_w", "recently_subdivided"))
    evidence.initialize(change.old_voxel_identity)
    evidence.update({"max_w": torch.tensor([1.0, 5.0, 9.0])}, momentum=0.0)

    model = module.SVAdaptive()
    model._vox_size_inv = torch.tensor([1.0])
    model._vox_size_inv_signature = object()
    model._grid_pts_xyz = torch.tensor([[1.0, 2.0, 3.0]])
    model._grid_pts_xyz_signature = object()
    seen = []
    model.register_layout_change_callback(evidence)
    model.register_layout_change_callback(lambda event: seen.append(event.operation))
    model.notify_layout_change(change)

    assert model.layout_version == 1
    assert seen == ["subdivide"]
    assert not hasattr(model, "_vox_size_inv")
    assert not hasattr(model, "_grid_pts_xyz")
    assert evidence.keys.tolist() == change.new_voxel_identity.tolist()
    assert evidence.values["max_w"][:, 0].tolist() == [1.0, 9.0] + [5.0] * 8
    assert evidence.values["recently_subdivided"][:, 0].tolist() == [0.0, 0.0] + [1.0] * 8


def _load_sparse_voxel_model(monkeypatch):
    """Load only the adapter class, replacing CUDA-backed GeoSVR mixins."""
    cuda = ModuleType("svraster_cuda")
    cuda.meta = SimpleNamespace(MAX_NUM_LEVELS=16)
    monkeypatch.setitem(sys.modules, "svraster_cuda", cuda)

    mixins = (
        ("constructor", "SVConstructor"),
        ("properties", "SVProperties"),
        ("renderer", "SVRenderer"),
        ("adaptive", "SVAdaptive"),
        ("optimizer", "SVOptimizer"),
        ("io", "SVInOut"),
        ("pooling", "SVPooling"),
    )
    for module_name, class_name in mixins:
        module = ModuleType(f"src.sparse_voxel_gears.{module_name}")
        if class_name == "SVProperties":
            cls = type(
                class_name,
                (),
                {"voxel_corner_geo": property(
                    lambda self: self._geo_grid_pts[self.vox_key.long()])},
            )
        else:
            cls = type(class_name, (), {})
        setattr(module, class_name, cls)
        monkeypatch.setitem(sys.modules, module.__name__, module)

    name = "_cpu_test_sparse_voxel_model"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "src" / "sparse_voxel_model.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.SparseVoxelModel


def test_model_grid_adapter_gathers_and_applies_bounded_delta_on_cpu(monkeypatch):
    model_type = _load_sparse_voxel_model(monkeypatch)
    model = object.__new__(model_type)
    model._geo_grid_pts = torch.zeros(3, 1, requires_grad=True)
    model.vox_key = torch.tensor([[0, 1, 2, 0, 1, 2, 0, 1]])

    assert model.gather_voxel_corner_geometry().shape == (1, 8)
    stats = model.apply_grid_delta(
        delta=torch.tensor([10.0, -10.0, 3.0]),
        gate=torch.tensor([1.0, 1.0, 0.0]),
        step_size=0.5,
        max_delta=0.2,
        momentum_keep=0.0,
    )
    assert model._geo_grid_pts[:, 0].tolist() == pytest.approx([0.2, -0.2, 0.0])
    assert stats.changed_grid_fraction == pytest.approx(2 / 3)

