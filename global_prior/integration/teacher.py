"""Align clean teacher density fields to adaptive intermediate checkpoints."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from global_prior.data.scene_format import VoxelScene

from .octree_codec import MAX_NUM_LEVELS, decode_octpath


@dataclass(frozen=True)
class TeacherAlignment:
    target_logits: torch.Tensor
    valid: torch.Tensor
    exact: torch.Tensor

    @property
    def valid_fraction(self) -> float:
        return float(self.valid.float().mean()) if self.valid.numel() else 1.0

    @property
    def exact_fraction(self) -> float:
        return float(self.exact.float().mean()) if self.exact.numel() else 1.0


def _key(row: torch.Tensor) -> tuple[int, int, int]:
    values = row.reshape(-1).tolist()
    if len(values) != 3:
        raise ValueError("Teacher alignment requires [K, 3] integer XYZ grid keys")
    return int(values[0]), int(values[1]), int(values[2])


def _trilinear(corners: torch.Tensor, fraction: torch.Tensor) -> torch.Tensor:
    x, y, z = fraction.unbind()
    weights = torch.stack(
        [
            (1 - x) * (1 - y) * (1 - z),
            (1 - x) * (1 - y) * z,
            (1 - x) * y * (1 - z),
            (1 - x) * y * z,
            x * (1 - y) * (1 - z),
            x * (1 - y) * z,
            x * y * (1 - z),
            x * y * z,
        ]
    ).to(corners)
    return (weights[:, None] * corners.reshape(8, -1)).sum(dim=0)


@torch.no_grad()
def align_teacher_to_scene(
    scene: VoxelScene,
    teacher: VoxelScene,
    *,
    interpolate_missing: bool = True,
) -> TeacherAlignment:
    """Sample a clean teacher field at every input shared-grid coordinate.

    Exact XYZ matches are used first.  Points introduced or removed by adaptive
    layout changes are then evaluated trilinearly inside the finest active
    teacher voxel that contains them.  This avoids the incorrect assumption
    that shared-grid row positions are stable across checkpoints.
    """

    if scene.grid_pts_key.ndim != 2 or scene.grid_pts_key.shape[1] != 3:
        raise ValueError("scene.grid_pts_key must have shape [K, 3]")
    if teacher.grid_pts_key.ndim != 2 or teacher.grid_pts_key.shape[1] != 3:
        raise ValueError("teacher.grid_pts_key must have shape [K, 3]")
    if not torch.allclose(scene.scene_center, teacher.scene_center) or not torch.allclose(
        scene.scene_extent, teacher.scene_extent
    ):
        raise ValueError("Teacher and input checkpoints use different scene normalization")

    output = scene.geo_grid_logits.detach().clone()
    valid = torch.zeros(scene.num_grid_points, dtype=torch.bool, device=output.device)
    exact = torch.zeros_like(valid)
    teacher_key_map = {
        _key(row): index for index, row in enumerate(teacher.grid_pts_key.detach().cpu())
    }
    missing: list[int] = []
    for student_index, row in enumerate(scene.grid_pts_key.detach().cpu()):
        teacher_index = teacher_key_map.get(_key(row))
        if teacher_index is None:
            missing.append(student_index)
            continue
        output[student_index] = teacher.geo_grid_logits[teacher_index].to(output)
        valid[student_index] = True
        exact[student_index] = True

    if not interpolate_missing or not missing:
        return TeacherAlignment(output, valid[:, None], exact[:, None])

    teacher_coordinates = decode_octpath(teacher.octpath, teacher.octlevel).cpu()
    teacher_levels = teacher.octlevel.reshape(-1).long().cpu()
    active = {
        (int(level), int(coordinate[0]), int(coordinate[1]), int(coordinate[2])): index
        for index, (level, coordinate) in enumerate(
            zip(teacher_levels.tolist(), teacher_coordinates.tolist())
        )
    }
    corner_logits = teacher.geo_grid_logits[teacher.vox_key.long()].detach().cpu()
    query_keys = scene.grid_pts_key.detach().cpu().long()
    max_coordinate = 1 << MAX_NUM_LEVELS
    for student_index in missing:
        query = query_keys[student_index]
        found: tuple[int, int, int, int] | None = None
        for level in range(MAX_NUM_LEVELS, 0, -1):
            scale = 1 << (MAX_NUM_LEVELS - level)
            cell = torch.div(query, scale, rounding_mode="floor").clamp(0, (1 << level) - 1)
            identity = (level, int(cell[0]), int(cell[1]), int(cell[2]))
            teacher_voxel = active.get(identity)
            if teacher_voxel is not None:
                found = (teacher_voxel, int(cell[0]), int(cell[1]), int(cell[2]))
                break
        if found is None:
            continue
        teacher_voxel, x, y, z = found
        level = int(teacher_levels[teacher_voxel])
        scale = 1 << (MAX_NUM_LEVELS - level)
        base = torch.tensor([x, y, z], dtype=torch.long) * scale
        fraction = ((query - base).float() / float(scale)).clamp(0.0, 1.0)
        value = _trilinear(corner_logits[teacher_voxel], fraction)
        output[student_index] = value.to(output)
        valid[student_index] = True

    return TeacherAlignment(output, valid[:, None], exact[:, None])
