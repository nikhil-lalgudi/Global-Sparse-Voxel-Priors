#!/usr/bin/env python3
"""Export upstream GeoSVR checkpoints into versioned CPU-safe VoxelScene files."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
        "--num_cameras",
        type=int,
        default=None,
        help="Total scene cameras used to normalize visibility-count evidence",
    )
    parser.add_argument(
        "--evidence_file",
        type=Path,
        default=None,
        help=(
            "Optional EvidenceBuffer state for a single iteration. By default "
            "iterXXXXXX_evidence.pt is discovered beside each model checkpoint."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_cameras is not None and args.num_cameras <= 0:
        raise ValueError("--num_cameras must be positive")
    scene_id = args.scene_id or args.model_path.resolve().name
    iterations = sorted(set(args.iterations))
    if args.evidence_file is not None and len(iterations) != 1:
        raise ValueError("--evidence_file is valid only when exporting one iteration")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for iteration in iterations:
        source = checkpoint_path(args.model_path, iteration)
        evidence = EvidenceBuffer()
        automatic_evidence = source.with_name(f"iter{iteration:06d}_evidence.pt")
        evidence_source = args.evidence_file or (
            automatic_evidence if automatic_evidence.is_file() else None
        )
        if evidence_source is not None:
            evidence.load(evidence_source, device="cpu")
        exporter = VoxelStateExporter(
            coarse_level_offset=args.coarse_level_offset,
            evidence=evidence,
        )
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
            metadata={
                "source_sha256": sha256_file(source),
                **(
                    {"num_cameras": args.num_cameras}
                    if args.num_cameras is not None
                    else {}
                ),
            },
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
                "evidence_source": str(evidence_source) if evidence_source is not None else None,
                "valid_evidence_values": int(
                    sum(
                        int(exported.mask_column(f"has_evidence_{name}").sum())
                        for name in exported.evidence_names
                    )
                ),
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
            "num_cameras": args.num_cameras,
            "exports": records,
        },
        args.output_dir / "export_manifest.json",
    )


if __name__ == "__main__":
    main()
