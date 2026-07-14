#!/usr/bin/env python3
"""Validate and summarize one or more exported voxel-scene files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from global_prior.data.features import build_voxel_features
from global_prior.data.scene_format import VoxelScene


def summarize(path: Path) -> dict[str, object]:
    scene = VoxelScene.load(path)
    features = build_voxel_features(scene)
    edge_counts = torch.bincount(scene.resolved_edge_type(), minlength=6)
    return {
        "path": str(path),
        "scene_id": scene.scene_id,
        "iteration": scene.iteration,
        "voxels": scene.num_voxels,
        "grid_points": scene.num_grid_points,
        "edges": scene.num_edges,
        "edge_counts": edge_counts.tolist(),
        "levels": [int(scene.levels.min()), int(scene.levels.max())]
        if scene.num_voxels
        else [],
        "coarse_tokens": int(scene.coarse_ancestor_index.max()) + 1
        if scene.coarse_ancestor_index.numel()
        else 0,
        "feature_width": int(features.features.shape[1]),
        "has_teacher": scene.target_geo_grid_logits is not None,
        "evidence_names": list(scene.evidence_names),
        "mask_names": list(scene.mask_names),
        "metadata": scene.metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    records = [summarize(path) for path in args.scenes]
    if args.as_json:
        print(json.dumps(records, indent=2, default=str))
        return
    for record in records:
        print(
            f"{record['scene_id']}@{record['iteration']}: "
            f"N={record['voxels']:,} K={record['grid_points']:,} "
            f"E={record['edges']:,} F={record['feature_width']} "
            f"levels={record['levels']} teacher={record['has_teacher']}"
        )


if __name__ == "__main__":
    main()
