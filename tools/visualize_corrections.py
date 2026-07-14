#!/usr/bin/env python3
"""Render sparse-voxel correction predictions as a plot and scalar PLY."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from global_prior.data.scene_format import VoxelScene

try:  # Support both ``python -m tools...`` and direct script execution.
    from tools.visualize_gates import (
        gate_per_voxel,
        load_prediction,
        prediction_tensor,
        sample_indices,
        save_scatter_plot,
        write_scalar_ply,
    )
except ModuleNotFoundError:  # pragma: no cover - direct-script path.
    from visualize_gates import (  # type: ignore[no-redef]
        gate_per_voxel,
        load_prediction,
        prediction_tensor,
        sample_indices,
        save_scatter_plot,
        write_scalar_ply,
    )


CORRECTION_KEYS = (
    "voxel_corner_delta",
    "grid_delta",
    "correction",
    "delta",
    "density_delta",
)


def correction_per_voxel(
    correction: torch.Tensor,
    scene: VoxelScene,
    *,
    reduction: str = "mean_abs",
    layout: str = "auto",
) -> torch.Tensor:
    """Reduce voxel-corner or shared-grid corrections to one voxel scalar."""
    correction = correction.detach().cpu().float()
    if correction.ndim == 0:
        raise ValueError("correction must have a leading voxel or grid dimension")
    if layout not in {"auto", "voxel", "grid"}:
        raise ValueError("layout must be auto, voxel, or grid")
    if layout == "auto":
        if correction.shape[0] == scene.num_voxels and (
            correction.shape[0] != scene.num_grid_points
            or (correction.ndim >= 2 and correction.shape[1] == 8)
        ):
            layout = "voxel"
        elif correction.shape[0] == scene.num_grid_points:
            layout = "grid"
        elif correction.shape[0] == scene.num_voxels:
            layout = "voxel"
        else:
            raise ValueError(
                f"correction has {correction.shape[0]} rows, expected "
                f"N={scene.num_voxels} or K={scene.num_grid_points}"
            )

    if layout == "voxel":
        if correction.shape[0] != scene.num_voxels:
            raise ValueError(f"voxel correction must have N={scene.num_voxels} rows")
        per_voxel = correction.reshape(scene.num_voxels, -1)
    else:
        if correction.shape[0] != scene.num_grid_points:
            raise ValueError(f"grid correction must have K={scene.num_grid_points} rows")
        grid = correction.reshape(scene.num_grid_points, -1)
        per_voxel = grid[scene.vox_key.long().cpu()].reshape(scene.num_voxels, -1)

    if not bool(torch.isfinite(per_voxel).all()):
        raise ValueError("correction contains NaN or infinity")
    if reduction == "signed_mean":
        return per_voxel.mean(dim=1)
    if reduction == "mean_abs":
        return per_voxel.abs().mean(dim=1)
    if reduction == "max_abs":
        return per_voxel.abs().amax(dim=1)
    raise ValueError("reduction must be signed_mean, mean_abs, or max_abs")


def robust_value_range(values: torch.Tensor, signed: bool) -> tuple[float, float]:
    if values.numel() == 0:
        return (-1.0, 1.0) if signed else (0.0, 1.0)
    if signed:
        limit = max(float(torch.quantile(values.abs().float(), 0.99)), 1e-8)
        return -limit, limit
    upper = max(float(torch.quantile(values.float(), 0.99)), 1e-8)
    return 0.0, upper


def resolve_outputs(output: Path, scene_id: str, ply: Path | None) -> tuple[Path, Path]:
    if output.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf", ".svg"}:
        plot_path = output
    else:
        plot_path = output / f"{scene_id}_corrections.png"
    return plot_path, ply or plot_path.with_suffix(".ply")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="Exported VoxelScene .pt file")
    parser.add_argument("--predictions", type=Path, required=True, help="Tensor or prediction mapping")
    parser.add_argument("--key", default=None, help="Optional dotted correction tensor key")
    parser.add_argument(
        "--gate_key",
        default=None,
        help="Optional dotted gate key; multiplies reduced corrections by the per-voxel gate",
    )
    parser.add_argument("--layout", choices=("auto", "voxel", "grid"), default="auto")
    parser.add_argument(
        "--reduction",
        choices=("signed_mean", "mean_abs", "max_abs"),
        default="mean_abs",
    )
    parser.add_argument("--output", type=Path, required=True, help="Plot path or output directory")
    parser.add_argument("--ply", type=Path, default=None)
    parser.add_argument("--max_points", type=int, default=250_000)
    parser.add_argument("--point_size", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene = VoxelScene.load(args.scene)
    payload = load_prediction(args.predictions)
    selected_key, tensor = prediction_tensor(
        payload,
        key=args.key,
        candidates=CORRECTION_KEYS,
    )
    values = correction_per_voxel(
        tensor,
        scene,
        reduction=args.reduction,
        layout=args.layout,
    )
    if args.gate_key is not None:
        _, gate = prediction_tensor(payload, key=args.gate_key)
        values = values * gate_per_voxel(gate, scene)
    indices = sample_indices(scene.num_voxels, args.max_points, args.seed)
    xyz = scene.vox_center.detach().cpu()[indices]
    shown = values[indices]
    signed = args.reduction == "signed_mean"
    value_range = robust_value_range(values, signed=signed)
    cmap = "coolwarm" if signed else "magma"
    plot_path, ply_path = resolve_outputs(args.output, scene.scene_id, args.ply)
    save_scatter_plot(
        plot_path,
        xyz,
        shown,
        title=f"{scene.scene_id} — {selected_key} ({args.reduction})",
        label="correction",
        cmap=cmap,
        value_range=value_range,
        point_size=args.point_size,
    )
    write_scalar_ply(
        ply_path,
        xyz,
        shown,
        property_name="correction",
        cmap=cmap,
        value_range=value_range,
    )
    print(f"saved correction plot: {plot_path}")
    print(f"saved correction PLY:  {ply_path}")


if __name__ == "__main__":
    main()
