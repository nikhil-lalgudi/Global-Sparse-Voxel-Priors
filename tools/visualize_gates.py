#!/usr/bin/env python3
"""Render prior gate predictions over an exported sparse-voxel scene."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import numpy as np
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from global_prior.data.scene_format import VoxelScene


GATE_KEYS = ("fused_gate", "voxel_gate", "gate", "learned_gate")


def load_prediction(path: str | Path) -> Any:
    """Load a tensor or weights-only prediction mapping on CPU."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.0.
        return torch.load(path, map_location="cpu")


def prediction_tensor(
    payload: Any,
    *,
    key: str | None = None,
    candidates: Sequence[str] = GATE_KEYS,
) -> tuple[str, torch.Tensor]:
    """Select a tensor from a raw tensor or a shallow/nested prediction map."""
    if torch.is_tensor(payload):
        return key or "tensor", payload.detach().cpu()
    if not isinstance(payload, Mapping):
        raise TypeError("prediction file must contain a tensor or a mapping of tensors")

    if key is not None:
        value: Any = payload
        for component in key.split("."):
            if not isinstance(value, Mapping) or component not in value:
                raise KeyError(f"prediction key {key!r} was not found")
            value = value[component]
        if not torch.is_tensor(value):
            raise TypeError(f"prediction key {key!r} is not a tensor")
        return key, value.detach().cpu()

    for candidate in candidates:
        value = payload.get(candidate)
        if torch.is_tensor(value):
            return candidate, value.detach().cpu()
    for container_name in ("prediction", "predictions", "output", "outputs"):
        nested = payload.get(container_name)
        if isinstance(nested, Mapping):
            for candidate in candidates:
                value = nested.get(candidate)
                if torch.is_tensor(value):
                    return f"{container_name}.{candidate}", value.detach().cpu()
    available = sorted(str(name) for name, value in payload.items() if torch.is_tensor(value))
    raise KeyError(
        "no gate tensor found; pass --key. Available top-level tensor keys: "
        + (", ".join(available) if available else "none")
    )


def gate_per_voxel(gate: torch.Tensor, scene: VoxelScene) -> torch.Tensor:
    """Convert per-voxel or per-grid gate values to one scalar per voxel."""
    gate = gate.detach().cpu().float()
    if gate.ndim == 0:
        raise ValueError("gate prediction must have a leading voxel or grid dimension")
    if gate.shape[0] == scene.num_voxels:
        value = gate.reshape(scene.num_voxels, -1).mean(dim=1)
    elif gate.shape[0] == scene.num_grid_points:
        grid = gate.reshape(scene.num_grid_points, -1).mean(dim=1)
        value = grid[scene.vox_key.long().cpu()].mean(dim=1)
    else:
        raise ValueError(
            f"gate has {gate.shape[0]} rows, expected N={scene.num_voxels} "
            f"voxels or K={scene.num_grid_points} grid points"
        )
    if not bool(torch.isfinite(value).all()):
        raise ValueError("gate prediction contains NaN or infinity")
    tolerance = 1e-5
    if bool(((value < -tolerance) | (value > 1.0 + tolerance)).any()):
        raise ValueError("gate values must lie in [0, 1]")
    return value.clamp(0.0, 1.0)


def sample_indices(count: int, maximum: int, seed: int = 0) -> torch.Tensor:
    if maximum <= 0:
        raise ValueError("maximum plot points must be positive")
    if count <= maximum:
        return torch.arange(count)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randperm(count, generator=generator)[:maximum].sort().values


def _rgb_colors(values: np.ndarray, *, cmap: str, vmin: float, vmax: float) -> np.ndarray:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        from matplotlib import colormaps
        from matplotlib.colors import Normalize
    except ImportError as error:  # pragma: no cover - exercised only without optional deps.
        raise RuntimeError("visualization requires matplotlib; install the evaluation extra") from error
    normalized = Normalize(vmin=vmin, vmax=vmax, clip=True)(values)
    return np.rint(colormaps[cmap](normalized)[:, :3] * 255.0).astype(np.uint8)


def write_scalar_ply(
    path: str | Path,
    xyz: torch.Tensor,
    values: torch.Tensor,
    *,
    property_name: str,
    cmap: str = "viridis",
    value_range: tuple[float, float] | None = None,
) -> Path:
    """Write an ASCII PLY with a scalar property and display-ready RGB."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    points = xyz.detach().cpu().float().reshape(-1, 3).numpy()
    scalar = values.detach().cpu().float().reshape(-1).numpy()
    if len(points) != len(scalar):
        raise ValueError("xyz and scalar values must have the same row count")
    if not np.isfinite(points).all() or not np.isfinite(scalar).all():
        raise ValueError("PLY values must be finite")
    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", property_name)
    if not safe_name or safe_name[0].isdigit():
        safe_name = f"value_{safe_name}"
    if value_range is None:
        vmin = float(scalar.min()) if scalar.size else 0.0
        vmax = float(scalar.max()) if scalar.size else 1.0
    else:
        vmin, vmax = map(float, value_range)
    if vmax <= vmin:
        vmax = vmin + 1.0
    colors = _rgb_colors(scalar, cmap=cmap, vmin=vmin, vmax=vmax)

    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write("comment generated by tools/visualize_gates.py\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write(f"property float {safe_name}\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for point, value, color in zip(points, scalar, colors, strict=True):
            handle.write(
                f"{point[0]:.9g} {point[1]:.9g} {point[2]:.9g} {value:.9g} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )
    return destination


def save_scatter_plot(
    path: str | Path,
    xyz: torch.Tensor,
    values: torch.Tensor,
    *,
    title: str,
    label: str,
    cmap: str = "viridis",
    value_range: tuple[float, float] | None = None,
    point_size: float = 4.0,
) -> Path:
    """Save a deterministic headless 3D scatter plot."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("visualization requires matplotlib; install the evaluation extra") from error

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    points = xyz.detach().cpu().float().reshape(-1, 3).numpy()
    scalar = values.detach().cpu().float().reshape(-1).numpy()
    if len(points) != len(scalar):
        raise ValueError("xyz and scalar values must have the same row count")
    figure = plt.figure(figsize=(8, 7), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    kwargs: dict[str, Any] = {"cmap": cmap, "s": point_size, "linewidths": 0, "alpha": 0.9}
    if value_range is not None:
        kwargs.update(vmin=float(value_range[0]), vmax=float(value_range[1]))
    artist = axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=scalar, **kwargs)
    axis.set(title=title, xlabel="x", ylabel="y", zlabel="z")
    if len(points):
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (lower + upper) * 0.5
        radius = max(float((upper - lower).max()) * 0.5, 1e-6)
        axis.set_xlim(center[0] - radius, center[0] + radius)
        axis.set_ylim(center[1] - radius, center[1] + radius)
        axis.set_zlim(center[2] - radius, center[2] + radius)
    figure.colorbar(artist, ax=axis, shrink=0.72, pad=0.08, label=label)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def resolve_outputs(output: Path, scene_id: str, ply: Path | None) -> tuple[Path, Path]:
    if output.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf", ".svg"}:
        plot_path = output
    else:
        plot_path = output / f"{scene_id}_gates.png"
    return plot_path, ply or plot_path.with_suffix(".ply")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="Exported VoxelScene .pt file")
    parser.add_argument("--predictions", type=Path, required=True, help="Tensor or prediction mapping")
    parser.add_argument("--key", default=None, help="Optional dotted prediction tensor key")
    parser.add_argument("--output", type=Path, required=True, help="Plot path or output directory")
    parser.add_argument("--ply", type=Path, default=None, help="Optional PLY path")
    parser.add_argument("--max_points", type=int, default=250_000)
    parser.add_argument("--point_size", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0, help="Deterministic display subsampling seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene = VoxelScene.load(args.scene)
    selected_key, tensor = prediction_tensor(load_prediction(args.predictions), key=args.key)
    gates = gate_per_voxel(tensor, scene)
    indices = sample_indices(scene.num_voxels, args.max_points, args.seed)
    xyz = scene.vox_center.detach().cpu()[indices]
    shown = gates[indices]
    plot_path, ply_path = resolve_outputs(args.output, scene.scene_id, args.ply)
    save_scatter_plot(
        plot_path,
        xyz,
        shown,
        title=f"{scene.scene_id} — {selected_key}",
        label="gate",
        value_range=(0.0, 1.0),
        point_size=args.point_size,
    )
    write_scalar_ply(
        ply_path,
        xyz,
        shown,
        property_name="gate",
        value_range=(0.0, 1.0),
    )
    print(f"saved gate plot: {plot_path}")
    print(f"saved gate PLY:  {ply_path}")


if __name__ == "__main__":
    main()
