#!/usr/bin/env python3
"""Export upstream GeoSVR checkpoints into versioned CPU-safe VoxelScene files."""

from __future__ import annotations

import argparse
from pathlib import Path

from global_prior.integration.evidence import EvidenceBuffer
from global_prior.integration.exporter import VoxelStateExporter, load_geosvr_checkpoint_cpu
from global_prior.utils import atomic_json_dump, sha256_file


def checkpoint_path(model_path: Path, iteration: int) -> Path:
    candidates = (
        model_path / "checkpoints" / f"iter{iteration:06d}_model.pt",
        model_path / f"iter{iteration:06d}_model.pt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find iter{iteration:06d}_model.pt under {model_path} or its checkpoints/ directory"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--iterations", type=int, nargs="+", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--scene_id", default=None)
    parser.add_argument("--coarse_level_offset", type=int, default=3)
    parser.add_argument(
        "--evidence_file",
        type=Path,
        default=None,
        help="Optional torch file containing an EvidenceBuffer state_dict",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_id = args.scene_id or args.model_path.resolve().name
    evidence = EvidenceBuffer()
    if args.evidence_file is not None:
        import torch

        try:
            state = torch.load(args.evidence_file, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(args.evidence_file, map_location="cpu")
        evidence.load_state_dict(state)
    exporter = VoxelStateExporter(
        coarse_level_offset=args.coarse_level_offset,
        evidence=evidence,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for iteration in sorted(set(args.iterations)):
        source = checkpoint_path(args.model_path, iteration)
        destination = args.output_dir / f"{scene_id}_iter{iteration:06d}.pt"
        if destination.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {destination}; pass --overwrite")
        # Load explicitly before export so layout/checkpoint corruption errors
        # are reported against the source file rather than the output path.
        model = load_geosvr_checkpoint_cpu(source)
        exported = exporter.from_model(
            model,
            scene_id=scene_id,
            iteration=iteration,
            metadata={"source_sha256": sha256_file(source)},
        )
        exported.save(destination)
        records.append(
            {
                "iteration": iteration,
                "source": str(source),
                "output": str(destination),
                "voxels": exported.num_voxels,
                "grid_points": exported.num_grid_points,
                "edges": exported.num_edges,
                "sha256": sha256_file(destination),
            }
        )
        print(
            f"exported {scene_id}@{iteration}: "
            f"N={exported.num_voxels:,}, K={exported.num_grid_points:,}, E={exported.num_edges:,}"
        )
    atomic_json_dump(
        {
            "scene_id": scene_id,
            "model_path": str(args.model_path),
            "coarse_level_offset": args.coarse_level_offset,
            "exports": records,
        },
        args.output_dir / "export_manifest.json",
    )


if __name__ == "__main__":
    main()
