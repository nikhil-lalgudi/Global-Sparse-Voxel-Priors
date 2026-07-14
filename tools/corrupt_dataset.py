#!/usr/bin/env python3
"""Create a replayable, per-view photometrically corrupted dataset copy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Mapping

import numpy as np
from PIL import Image
import torch
import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from global_prior.data.corruption import (
    PhotometricCorruptionConfig,
    apply_photometric_corruption,
)
from global_prior.utils import sha256_file


IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".pgm",
    ".png",
    ".ppm",
    ".tif",
    ".tiff",
    ".webp",
}
MANIFEST_NAME = "corruption_manifest.json"


def load_corruption_config(path: str | Path) -> tuple[dict[str, Any], PhotometricCorruptionConfig]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, Mapping):
        raise TypeError("corruption YAML root must be a mapping")
    raw = dict(payload)
    if not isinstance(raw.get("name"), str) or not raw["name"].strip():
        raise ValueError("corruption config requires a non-empty name")
    if "corruptions" not in raw or not isinstance(raw["corruptions"], list):
        raise ValueError("corruption config requires a corruptions list")
    return raw, PhotometricCorruptionConfig.from_mapping(raw)


def image_seed(root_seed: int, relative_path: str | Path) -> int:
    """Derive a stable seed independent of traversal order and platform separators."""
    normalized = Path(relative_path).as_posix()
    digest = hashlib.sha256(f"{int(root_seed)}\0{normalized}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _paths_overlap(source: Path, output: Path) -> bool:
    return source == output or source in output.parents or output in source.parents


def validate_paths(source_path: str | Path, output_path: str | Path) -> tuple[Path, Path]:
    source = Path(source_path).expanduser().resolve(strict=True)
    output = Path(output_path).expanduser().resolve(strict=False)
    if not source.is_dir():
        raise NotADirectoryError(source)
    if _paths_overlap(source, output):
        raise ValueError("source and output datasets must be separate, non-overlapping directories")
    return source, output


def discover_images(source: Path, images_subdir: str | None = "images") -> list[Path]:
    if images_subdir:
        relative_root = Path(images_subdir)
        if relative_root.is_absolute() or ".." in relative_root.parts:
            raise ValueError("images_subdir must be a safe path relative to the dataset root")
        search_root = source / relative_root
        if not search_root.is_dir():
            raise FileNotFoundError(
                f"image directory {search_root} does not exist; pass --images_subdir . "
                "to scan the whole dataset"
            )
    else:
        search_root = source
    return sorted(
        (
            path
            for path in search_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.relative_to(source).as_posix(),
    )


def _image_to_tensor(image: Image.Image) -> tuple[torch.Tensor, Image.Image | None]:
    alpha: Image.Image | None = None
    if "A" in image.getbands():
        alpha = image.getchannel("A").copy()
    rgb = image.convert("RGB")
    array = np.array(rgb, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous(), alpha


def _record_applied(parameters: Mapping[str, Any]) -> bool:
    return any(name != "skipped_effects" for name in parameters)


def _save_corrupted_image(
    destination: Path,
    tensor: torch.Tensor,
    *,
    alpha: Image.Image | None,
    source_format: str | None,
    source_info: Mapping[str, Any],
) -> None:
    array = (
        tensor.detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).mul(255.0).round().byte().numpy()
    )
    output = Image.fromarray(array, mode="RGB")
    if alpha is not None and destination.suffix.lower() not in {".jpg", ".jpeg"}:
        output.putalpha(alpha)
    save_kwargs: dict[str, Any] = {}
    for metadata_name in ("icc_profile", "exif", "dpi"):
        if metadata_name in source_info:
            save_kwargs[metadata_name] = source_info[metadata_name]
    if destination.suffix.lower() in {".jpg", ".jpeg"}:
        save_kwargs.update(quality=95, subsampling=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        destination.unlink()
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        output.save(temporary, format=source_format, **save_kwargs)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def corrupt_one_image(
    source: Path,
    destination: Path,
    *,
    config: PhotometricCorruptionConfig,
    seed: int,
) -> dict[str, Any]:
    """Corrupt one image and return its exact replay record."""
    input_hash = sha256_file(source)
    with Image.open(source) as image:
        image.load()
        original_mode = image.mode
        original_size = list(image.size)
        source_format = image.format
        source_info = dict(image.info)
        tensor, alpha = _image_to_tensor(image)
    corrupted, record = apply_photometric_corruption(
        tensor,
        config,
        seed=seed,
        return_record=True,
    )
    parameters = dict(record.per_view[0])
    if _record_applied(parameters):
        _save_corrupted_image(
            destination,
            corrupted,
            alpha=alpha,
            source_format=source_format,
            source_info=source_info,
        )
    return {
        "seed": seed,
        "parameters": parameters,
        "record": record.to_dict(),
        "input_sha256": input_hash,
        "output_sha256": sha256_file(destination),
        "mode": original_mode,
        "size": original_size,
        "applied": _record_applied(parameters),
    }


def _atomic_json(payload: Any, destination: Path) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(destination)


def corrupt_dataset(
    source_path: str | Path,
    output_path: str | Path,
    config_path: str | Path,
    *,
    seed: int,
    images_subdir: str | None = "images",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Copy a dataset, corrupt its input views, and atomically publish it."""
    source, output = validate_paths(source_path, output_path)
    config_path = Path(config_path).expanduser().resolve(strict=True)
    raw_config, config = load_corruption_config(config_path)
    images = discover_images(source, images_subdir=images_subdir)
    if not images:
        raise FileNotFoundError(f"no supported images found under {source}")
    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {output}; pass --overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging.", dir=output.parent))
    staging = staging_root / "dataset"
    try:
        shutil.copytree(source, staging, symlinks=True, copy_function=shutil.copy2)
        records: list[dict[str, Any]] = []
        for source_image in images:
            relative = source_image.relative_to(source)
            per_image_seed = image_seed(seed, relative)
            record = corrupt_one_image(
                source_image,
                staging / relative,
                config=config,
                seed=per_image_seed,
            )
            records.append({"path": relative.as_posix(), **record})
        manifest: dict[str, Any] = {
            "format": "global_sparse_voxel_prior.corruption_manifest",
            "version": 1,
            "name": raw_config["name"],
            "severity": config.severity,
            "seed": int(seed),
            "source_path": str(source),
            "output_path": str(output),
            "images_subdir": images_subdir,
            "config_path": str(config_path),
            "config_sha256": sha256_file(config_path),
            "config": raw_config,
            "num_images": len(records),
            "images": records,
        }
        _atomic_json(manifest, staging / MANIFEST_NAME)
        if output.exists():
            if output.is_dir() and not output.is_symlink():
                shutil.rmtree(output)
            else:
                output.unlink()
        staging.replace(output)
        return manifest
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_path", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument(
        "--images_subdir",
        default="images",
        help="Relative image tree (default: images); use '.' to scan the full dataset",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images_subdir = None if args.images_subdir in {"", "."} else args.images_subdir
    manifest = corrupt_dataset(
        args.source_path,
        args.output_path,
        args.config,
        seed=args.seed,
        images_subdir=images_subdir,
        overwrite=args.overwrite,
    )
    print(
        f"wrote {manifest['num_images']} corrupted views to {args.output_path} "
        f"({manifest['name']}, seed={args.seed})"
    )
    print(f"manifest: {args.output_path / MANIFEST_NAME}")


if __name__ == "__main__":
    main()
