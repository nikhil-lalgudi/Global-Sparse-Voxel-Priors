#!/usr/bin/env python3
"""Align a converged clean GeoSVR teacher to intermediate adaptive scenes."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from global_prior.data.dataset import discover_scene_files
from global_prior.data.scene_format import VoxelScene
from global_prior.integration.teacher import align_teacher_to_scene
from global_prior.utils import atomic_json_dump, sha256_file


def _align_normals(scene: VoxelScene, teacher: VoxelScene) -> tuple[torch.Tensor | None, float]:
    if teacher.voxel_normals is None and teacher.target_normals is None:
        return None, 0.0
    source = teacher.target_normals if teacher.target_normals is not None else teacher.voxel_normals
    assert source is not None
    lookup = {
        (int(path), int(level)): index
        for index, (path, level) in enumerate(
            zip(teacher.paths.tolist(), teacher.levels.tolist())
        )
    }
    target = torch.zeros(scene.num_voxels, 3, dtype=source.dtype)
    matched = 0
    for index, (path, level) in enumerate(zip(scene.paths.tolist(), scene.levels.tolist())):
        teacher_index = lookup.get((int(path), int(level)))
        if teacher_index is not None:
            target[index] = source[teacher_index].cpu()
            matched += 1
    return target, matched / max(scene.num_voxels, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--teacher_iteration", type=int, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--include_teacher", action="store_true")
    parser.add_argument("--exact_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = discover_scene_files([args.input_dir])
    if not files:
        raise FileNotFoundError(f"No voxel scenes found under {args.input_dir}")
    scenes = [(path, VoxelScene.load(path)) for path in files]
    teachers = [(path, scene) for path, scene in scenes if scene.iteration == args.teacher_iteration]
    if len(teachers) != 1:
        raise ValueError(
            f"Expected exactly one teacher at iteration {args.teacher_iteration}, found {len(teachers)}"
        )
    teacher_path, teacher = teachers[0]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for source_path, scene in scenes:
        if scene.scene_id != teacher.scene_id:
            raise ValueError(
                f"Input directory mixes scene IDs {scene.scene_id!r} and {teacher.scene_id!r}"
            )
        if scene.iteration == args.teacher_iteration and not args.include_teacher:
            continue
        alignment = align_teacher_to_scene(
            scene,
            teacher,
            interpolate_missing=not args.exact_only,
        )
        target_normals, normal_fraction = _align_normals(scene, teacher)
        metadata = dict(scene.metadata)
        metadata.update(
            {
                "teacher_iteration": teacher.iteration,
                "teacher_source": str(teacher_path),
                "teacher_sha256": sha256_file(teacher_path),
                "teacher_grid_valid_fraction": alignment.valid_fraction,
                "teacher_grid_exact_fraction": alignment.exact_fraction,
                "teacher_normal_exact_fraction": normal_fraction,
            }
        )
        paired = scene.replace(
            target_geo_grid_logits=alignment.target_logits,
            target_grid_mask=alignment.valid,
            target_normals=target_normals,
            metadata=metadata,
        )
        destination = args.output_dir / f"{scene.scene_id}_iter{scene.iteration:06d}_teacher.pt"
        if destination.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {destination}; pass --overwrite")
        paired.save(destination)
        records.append(
            {
                "input": str(source_path),
                "output": str(destination),
                "iteration": scene.iteration,
                "grid_valid_fraction": alignment.valid_fraction,
                "grid_exact_fraction": alignment.exact_fraction,
                "normal_exact_fraction": normal_fraction,
                "sha256": sha256_file(destination),
            }
        )
        print(
            f"paired {scene.scene_id}@{scene.iteration}: "
            f"grid valid={alignment.valid_fraction:.1%}, exact={alignment.exact_fraction:.1%}"
        )
    atomic_json_dump(
        {
            "scene_id": teacher.scene_id,
            "teacher_iteration": teacher.iteration,
            "teacher": str(teacher_path),
            "pairs": records,
        },
        args.output_dir / "teacher_manifest.json",
    )


if __name__ == "__main__":
    main()
