#!/usr/bin/env python3
"""Build deterministic pixel masks for Section 21.4 ambiguity metrics.

Masks are written as lossless 8-bit PNGs under one directory per region type.
The source image tree is preserved below each region directory so that masks
can be paired with views without relying on filename-only matching.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from global_prior.utils import sha256_file
from tools.corrupt_dataset import IMAGE_SUFFIXES, MANIFEST_NAME, discover_images


REGION_MASK_MANIFEST = "region_masks_manifest.json"
CORRUPTION_REGION_FIELDS = {
    "cast_shadow": "shadows",
    "texture_attenuation": "texture_regions",
    "specular_overlay": "speculars",
}
SCALAR_REGION_SPECS = {
    "high_cross_view_variance": ("cross_view_variance", "high"),
    "low_visibility": ("visibility", "low"),
    "high_depth_disagreement": ("depth_disagreement", "high"),
}


def _safe_relative_path(value: str | Path) -> Path:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or relative == Path("."):
        raise ValueError(f"unsafe image path in corruption manifest: {value!r}")
    return relative


def _mask_relative_path(
    image_relative: Path, images_subdir: str | None
) -> Path:
    """Match evaluator view names while preserving nested paths below the image root."""

    if images_subdir:
        try:
            return image_relative.relative_to(Path(images_subdir))
        except ValueError as error:
            raise ValueError(
                f"image {image_relative} is outside images_subdir={images_subdir!r}"
            ) from error
    return image_relative


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        image.load()
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def gradient_magnitude(rgb: np.ndarray) -> np.ndarray:
    """Return deterministic luminance Sobel magnitude in normalized units."""
    array = np.asarray(rgb, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("RGB input must have shape [H,W,3]")
    if not np.isfinite(array).all():
        raise ValueError("RGB input contains NaN or infinity")
    luminance = (
        0.2126 * array[..., 0] + 0.7152 * array[..., 1] + 0.0722 * array[..., 2]
    )
    padded = np.pad(luminance, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -padded[:-2, :-2]
        + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2]
        + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2]
        + padded[2:, 2:]
    ) / 8.0
    gy = (
        -padded[:-2, :-2]
        - 2.0 * padded[:-2, 1:-1]
        - padded[:-2, 2:]
        + padded[2:, :-2]
        + 2.0 * padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 8.0
    return np.sqrt(gx * gx + gy * gy).astype(np.float32, copy=False)


def low_gradient_mask(rgb: np.ndarray, threshold: float) -> np.ndarray:
    if not math.isfinite(float(threshold)) or threshold < 0:
        raise ValueError("low-gradient threshold must be finite and non-negative")
    return gradient_magnitude(rgb) <= float(threshold)


def ellipse_field(
    height: int,
    width: int,
    parameters: Mapping[str, Any],
) -> np.ndarray:
    """Reproduce the normalized Gaussian ellipse used by image corruption."""
    if height <= 0 or width <= 0:
        raise ValueError("mask dimensions must be positive")
    try:
        center_x, center_y = (float(value) for value in parameters["center"])
        radius_x, radius_y = (max(float(value), 1e-4) for value in parameters["radii"])
        angle = float(parameters["angle"])
        softness = max(float(parameters.get("softness", 1.0)), 1e-4)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid ellipse parameters in corruption manifest") from error
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, height, dtype=np.float32),
        np.linspace(-1.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    cosine, sine = np.cos(angle), np.sin(angle)
    dx, dy = xx - center_x, yy - center_y
    rotated_x = cosine * dx + sine * dy
    rotated_y = -sine * dx + cosine * dy
    squared = (rotated_x / radius_x) ** 2 + (rotated_y / radius_y) ** 2
    return np.exp(-0.5 * squared / softness).astype(np.float32, copy=False)


def corruption_region_masks(
    height: int,
    width: int,
    parameters: Mapping[str, Any],
    *,
    field_threshold: float,
) -> dict[str, np.ndarray]:
    """Rasterize the replayable regions stored for one corrupted view."""
    if not 0 < field_threshold <= 1:
        raise ValueError("corruption field threshold must lie in (0, 1]")
    masks: dict[str, np.ndarray] = {}
    for region_name, parameter_name in CORRUPTION_REGION_FIELDS.items():
        mask = np.zeros((height, width), dtype=bool)
        regions = parameters.get(parameter_name, ())
        if not isinstance(regions, Sequence) or isinstance(regions, (str, bytes)):
            raise ValueError(f"{parameter_name} in corruption manifest must be a sequence")
        for region in regions:
            if not isinstance(region, Mapping):
                raise ValueError(f"{parameter_name} entries must be mappings")
            mask |= ellipse_field(height, width, region) >= field_threshold
        masks[region_name] = mask
    masks["synthetic_corruption"] = np.logical_or.reduce(tuple(masks.values()))
    return masks


def load_corruption_records(path: str | Path) -> tuple[Path, dict[Path, Mapping[str, Any]]]:
    source = Path(path).expanduser().resolve(strict=True)
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise TypeError("corruption manifest root must be a mapping")
    if payload.get("format") != "global_sparse_voxel_prior.corruption_manifest":
        raise ValueError("unsupported corruption manifest format")
    if int(payload.get("version", -1)) != 1:
        raise ValueError("unsupported corruption manifest version")
    entries = payload.get("images")
    if not isinstance(entries, list):
        raise ValueError("corruption manifest requires an images list")
    records: dict[Path, Mapping[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("corruption manifest image entries must be mappings")
        relative = _safe_relative_path(str(entry.get("path", "")))
        if relative in records:
            raise ValueError(f"duplicate image path in corruption manifest: {relative}")
        parameters = entry.get("parameters", {})
        if not isinstance(parameters, Mapping):
            raise ValueError(f"corruption parameters for {relative} must be a mapping")
        records[relative] = parameters
    return source, records


def _scalar_candidates(
    root: Path,
    image_relative: Path,
    *,
    images_subdir: str | None,
) -> list[Path]:
    relatives = [image_relative]
    if images_subdir:
        prefix = Path(images_subdir)
        try:
            relatives.append(image_relative.relative_to(prefix))
        except ValueError:
            pass
    candidates: list[Path] = []
    suffixes = (".npy", ".npz", *sorted(IMAGE_SUFFIXES))
    for relative in relatives:
        for suffix in suffixes:
            candidate = root / relative.with_suffix(suffix)
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates


def find_scalar_map(
    root: str | Path,
    image_relative: Path,
    *,
    images_subdir: str | None,
) -> Path:
    directory = Path(root).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    matches = [
        candidate for candidate in _scalar_candidates(
            directory, image_relative, images_subdir=images_subdir
        ) if candidate.is_file()
    ]
    if not matches:
        raise FileNotFoundError(f"no scalar map for {image_relative} under {directory}")
    if len(matches) > 1:
        choices = ", ".join(str(path) for path in matches)
        raise ValueError(f"multiple scalar maps match {image_relative}: {choices}")
    return matches[0]


def load_scalar_map(path: str | Path) -> np.ndarray:
    source = Path(path)
    if source.suffix.lower() == ".npy":
        array = np.load(source, allow_pickle=False)
    elif source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            keys = list(archive.files)
            if len(keys) != 1:
                raise ValueError(f"scalar-map NPZ must contain exactly one array: {source}")
            array = archive[keys[0]]
    elif source.suffix.lower() in IMAGE_SUFFIXES:
        with Image.open(source) as image:
            image.load()
            raw = np.asarray(image)
        if raw.ndim == 3:
            raw = raw[..., :3].astype(np.float32)
            array = 0.2126 * raw[..., 0] + 0.7152 * raw[..., 1] + 0.0722 * raw[..., 2]
        else:
            array = raw
        if np.issubdtype(raw.dtype, np.integer):
            array = np.asarray(array, dtype=np.float32) / float(np.iinfo(raw.dtype).max)
    else:
        raise ValueError(f"unsupported scalar-map format: {source}")
    result = np.asarray(array, dtype=np.float32).squeeze()
    if result.ndim != 2:
        raise ValueError(f"scalar map must have shape [H,W]: {source}")
    return result


def threshold_scalar_map(values: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    if not math.isfinite(float(threshold)):
        raise ValueError("scalar-map threshold must be finite")
    array = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(array)
    if direction == "high":
        return valid & (array >= float(threshold))
    if direction == "low":
        return valid & (array <= float(threshold))
    raise ValueError("threshold direction must be 'high' or 'low'")


def _write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the source view name for eval.py while forcing a lossless PNG
    # payload even when the original view name ends in .jpg or another suffix.
    Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, mode="L").save(
        path, format="PNG"
    )


def build_region_masks(
    dataset_path: str | Path,
    output_path: str | Path,
    *,
    images_subdir: str | None = "images",
    low_gradient_threshold: float = 0.03,
    corruption_manifest: str | Path | None = None,
    corruption_field_threshold: float = 0.5,
    cross_view_variance_dir: str | Path | None = None,
    cross_view_variance_threshold: float = 0.05,
    visibility_dir: str | Path | None = None,
    visibility_threshold: float = 2.0,
    depth_disagreement_dir: str | Path | None = None,
    depth_disagreement_threshold: float = 0.05,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build all configured masks and atomically publish their manifest."""
    dataset = Path(dataset_path).expanduser().resolve(strict=True)
    if not dataset.is_dir():
        raise NotADirectoryError(dataset)
    output = Path(output_path).expanduser().resolve(strict=False)
    if output == dataset:
        raise ValueError("output path must differ from the source dataset")
    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {output}; pass --overwrite")
    if not math.isfinite(float(low_gradient_threshold)) or low_gradient_threshold < 0:
        raise ValueError("low-gradient threshold must be finite and non-negative")

    images = discover_images(dataset, images_subdir=images_subdir)
    if not images:
        raise FileNotFoundError(f"no supported images found under {dataset}")
    relative_images = [path.relative_to(dataset) for path in images]
    mask_paths = [
        _mask_relative_path(relative, images_subdir) for relative in relative_images
    ]
    if len(set(mask_paths)) != len(mask_paths):
        raise ValueError("source image names collide after conversion to PNG mask paths")

    manifest_source: Path | None = None
    corruption_records: dict[Path, Mapping[str, Any]] = {}
    requested_manifest = Path(corruption_manifest) if corruption_manifest is not None else None
    auto_manifest = dataset / MANIFEST_NAME
    if requested_manifest is not None or auto_manifest.is_file():
        manifest_source, corruption_records = load_corruption_records(
            requested_manifest if requested_manifest is not None else auto_manifest
        )
        missing_records = sorted(
            (relative for relative in relative_images if relative not in corruption_records),
            key=Path.as_posix,
        )
        if missing_records:
            raise ValueError(
                "corruption manifest has no record for: "
                + ", ".join(path.as_posix() for path in missing_records)
            )

    scalar_inputs = {
        "high_cross_view_variance": (
            cross_view_variance_dir,
            cross_view_variance_threshold,
        ),
        "low_visibility": (visibility_dir, visibility_threshold),
        "high_depth_disagreement": (
            depth_disagreement_dir,
            depth_disagreement_threshold,
        ),
    }
    for root, _ in scalar_inputs.values():
        if root is not None and not Path(root).expanduser().resolve(strict=True).is_dir():
            raise NotADirectoryError(root)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging.", dir=output.parent))
    staging = staging_root / "region_masks"
    try:
        records: list[dict[str, Any]] = []
        region_names = ["low_gradient"]
        if corruption_records:
            region_names.extend((*CORRUPTION_REGION_FIELDS, "synthetic_corruption"))
        region_names.extend(name for name, (root, _) in scalar_inputs.items() if root is not None)

        for source, relative, mask_relative in zip(images, relative_images, mask_paths):
            rgb = _load_rgb(source)
            height, width = rgb.shape[:2]
            masks: dict[str, np.ndarray] = {
                "low_gradient": low_gradient_mask(rgb, low_gradient_threshold)
            }
            scalar_sources: dict[str, dict[str, str]] = {}
            if corruption_records:
                masks.update(
                    corruption_region_masks(
                        height,
                        width,
                        corruption_records[relative],
                        field_threshold=corruption_field_threshold,
                    )
                )
            for region_name, (root, threshold) in scalar_inputs.items():
                if root is None:
                    continue
                scalar_source = find_scalar_map(
                    root, relative, images_subdir=images_subdir
                )
                values = load_scalar_map(scalar_source)
                if values.shape != (height, width):
                    raise ValueError(
                        f"scalar map {scalar_source} has shape {values.shape}, expected "
                        f"{(height, width)} for {relative}"
                    )
                direction = SCALAR_REGION_SPECS[region_name][1]
                masks[region_name] = threshold_scalar_map(values, threshold, direction)
                scalar_sources[region_name] = {
                    "path": str(scalar_source),
                    "sha256": sha256_file(scalar_source),
                }

            output_masks: dict[str, dict[str, Any]] = {}
            for region_name, mask in masks.items():
                destination = staging / region_name / mask_relative
                _write_mask(destination, mask)
                output_masks[region_name] = {
                    "path": destination.relative_to(staging).as_posix(),
                    "pixels": int(mask.sum()),
                    "fraction": float(mask.mean()),
                    "sha256": sha256_file(destination),
                }
            records.append(
                {
                    "image": relative.as_posix(),
                    "image_sha256": sha256_file(source),
                    "height": height,
                    "width": width,
                    "masks": output_masks,
                    "scalar_sources": scalar_sources,
                }
            )

        payload: dict[str, Any] = {
            "format": "global_sparse_voxel_prior.region_masks",
            "version": 1,
            "dataset_path": str(dataset),
            "images_subdir": images_subdir,
            "num_images": len(records),
            "region_names": region_names,
            "thresholds": {
                "low_gradient": float(low_gradient_threshold),
                "corruption_field": float(corruption_field_threshold),
                "high_cross_view_variance": float(cross_view_variance_threshold),
                "low_visibility": float(visibility_threshold),
                "high_depth_disagreement": float(depth_disagreement_threshold),
            },
            "corruption_manifest": str(manifest_source) if manifest_source is not None else None,
            "corruption_manifest_sha256": (
                sha256_file(manifest_source) if manifest_source is not None else None
            ),
            "scalar_map_dirs": {
                SCALAR_REGION_SPECS[name][0]: (
                    str(Path(root).expanduser().resolve()) if root is not None else None
                )
                for name, (root, _) in scalar_inputs.items()
            },
            "images": records,
        }
        staging.mkdir(parents=True, exist_ok=True)
        with (staging / REGION_MASK_MANIFEST).open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        if output.exists():
            if output.is_dir() and not output.is_symlink():
                shutil.rmtree(output)
            else:
                output.unlink()
        staging.replace(output)
        return payload
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument(
        "--images_subdir",
        default="images",
        help="Relative image tree (default: images); use '.' to scan the full dataset",
    )
    parser.add_argument("--low_gradient_threshold", type=float, default=0.03)
    parser.add_argument(
        "--corruption_manifest",
        type=Path,
        help="Defaults to corruption_manifest.json in the dataset when present",
    )
    parser.add_argument("--corruption_field_threshold", type=float, default=0.5)
    parser.add_argument("--cross_view_variance_dir", type=Path)
    parser.add_argument("--cross_view_variance_threshold", type=float, default=0.05)
    parser.add_argument("--visibility_dir", type=Path)
    parser.add_argument("--visibility_threshold", type=float, default=2.0)
    parser.add_argument("--depth_disagreement_dir", type=Path)
    parser.add_argument("--depth_disagreement_threshold", type=float, default=0.05)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    images_subdir = None if args.images_subdir in {"", "."} else args.images_subdir
    payload = build_region_masks(
        args.dataset_path,
        args.output_path,
        images_subdir=images_subdir,
        low_gradient_threshold=args.low_gradient_threshold,
        corruption_manifest=args.corruption_manifest,
        corruption_field_threshold=args.corruption_field_threshold,
        cross_view_variance_dir=args.cross_view_variance_dir,
        cross_view_variance_threshold=args.cross_view_variance_threshold,
        visibility_dir=args.visibility_dir,
        visibility_threshold=args.visibility_threshold,
        depth_disagreement_dir=args.depth_disagreement_dir,
        depth_disagreement_threshold=args.depth_disagreement_threshold,
        overwrite=args.overwrite,
    )
    print(
        f"wrote {len(payload['region_names'])} region-mask families for "
        f"{payload['num_images']} views to {args.output_path}"
    )
    print(f"manifest: {args.output_path / REGION_MASK_MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
