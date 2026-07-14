from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from tools.build_region_masks import (
    REGION_MASK_MANIFEST,
    build_region_masks,
    corruption_region_masks,
    gradient_magnitude,
    load_scalar_map,
)


def _save_rgb(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB").save(path)


def _read_mask(root: Path, region: str, relative: str = "view.png") -> np.ndarray:
    with Image.open(root / region / relative) as image:
        return np.asarray(image, dtype=np.uint8) > 0


def test_gradient_magnitude_and_low_gradient_masks_are_deterministic(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    image = np.full((9, 11, 3), 80, dtype=np.uint8)
    image[:, 6:] = 240
    _save_rgb(dataset / "images" / "view.png", image)

    gradient = gradient_magnitude(image.astype(np.float32) / 255.0)
    assert gradient.shape == (9, 11)
    assert np.all(gradient[:, :4] < 1e-7)
    assert np.all(gradient[:, 5:7] > 0.1)

    first = tmp_path / "masks_a"
    second = tmp_path / "masks_b"
    first_manifest = build_region_masks(
        dataset, first, low_gradient_threshold=0.02
    )
    second_manifest = build_region_masks(
        dataset, second, low_gradient_threshold=0.02
    )
    first_mask = _read_mask(first, "low_gradient")
    second_mask = _read_mask(second, "low_gradient")
    assert np.array_equal(first_mask, second_mask)
    assert first_mask[:, :4].all()
    assert not first_mask[:, 5:7].any()
    assert first_manifest["images"][0]["masks"]["low_gradient"]["sha256"] == (
        second_manifest["images"][0]["masks"]["low_gradient"]["sha256"]
    )


def test_manifest_ellipses_and_scalar_maps_create_expected_region_masks(tmp_path: Path) -> None:
    dataset = tmp_path / "corrupted"
    _save_rgb(dataset / "images" / "view.png", np.full((7, 7, 3), 128, dtype=np.uint8))
    ellipse = {
        "center": [0.0, 0.0],
        "radii": [0.35, 0.35],
        "angle": 0.0,
        "softness": 1.0,
        "amplitude": 0.5,
    }
    corruption_manifest = {
        "format": "global_sparse_voxel_prior.corruption_manifest",
        "version": 1,
        "images": [
            {
                "path": "images/view.png",
                "parameters": {
                    "shadows": [ellipse],
                    "texture_regions": [],
                    "speculars": [{**ellipse, "center": [1.0, 1.0]}],
                },
            }
        ],
    }
    (dataset / "corruption_manifest.json").write_text(
        json.dumps(corruption_manifest), encoding="utf-8"
    )

    variance_dir = tmp_path / "variance"
    visibility_dir = tmp_path / "visibility"
    disagreement_dir = tmp_path / "disagreement"
    for directory in (variance_dir, visibility_dir, disagreement_dir):
        directory.mkdir()
    variance = np.zeros((7, 7), dtype=np.float32)
    variance[0, 0] = 0.4
    visibility = np.full((7, 7), 4.0, dtype=np.float32)
    visibility[1, 1] = 1.0
    visibility[2, 2] = np.nan
    disagreement = np.zeros((7, 7), dtype=np.float32)
    disagreement[3, 4] = 0.3
    np.save(variance_dir / "view.npy", variance)
    np.save(visibility_dir / "view.npy", visibility)
    np.save(disagreement_dir / "view.npy", disagreement)

    output = tmp_path / "masks"
    payload = build_region_masks(
        dataset,
        output,
        corruption_field_threshold=0.5,
        cross_view_variance_dir=variance_dir,
        cross_view_variance_threshold=0.2,
        visibility_dir=visibility_dir,
        visibility_threshold=2.0,
        depth_disagreement_dir=disagreement_dir,
        depth_disagreement_threshold=0.2,
    )

    shadow = _read_mask(output, "cast_shadow")
    texture = _read_mask(output, "texture_attenuation")
    specular = _read_mask(output, "specular_overlay")
    union = _read_mask(output, "synthetic_corruption")
    assert shadow[3, 3] and not shadow[0, 0]
    assert not texture.any()
    assert specular[6, 6]
    assert np.array_equal(union, shadow | texture | specular)
    assert _read_mask(output, "high_cross_view_variance").sum() == 1
    low_visibility = _read_mask(output, "low_visibility")
    assert low_visibility.sum() == 1 and low_visibility[1, 1]
    assert not low_visibility[2, 2]
    assert _read_mask(output, "high_depth_disagreement").sum() == 1

    on_disk = json.loads((output / REGION_MASK_MANIFEST).read_text(encoding="utf-8"))
    assert on_disk == payload
    assert payload["num_images"] == 1
    assert payload["images"][0]["image_sha256"]
    assert payload["images"][0]["scalar_sources"][
        "high_cross_view_variance"
    ]["sha256"]
    assert payload["region_names"] == [
        "low_gradient",
        "cast_shadow",
        "texture_attenuation",
        "specular_overlay",
        "synthetic_corruption",
        "high_cross_view_variance",
        "low_visibility",
        "high_depth_disagreement",
    ]


def test_corruption_mask_validation_and_scalar_npz_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="threshold"):
        corruption_region_masks(3, 3, {}, field_threshold=0.0)

    multi = tmp_path / "multi.npz"
    np.savez(multi, first=np.zeros((2, 2)), second=np.ones((2, 2)))
    with pytest.raises(ValueError, match="exactly one"):
        load_scalar_map(multi)

    with pytest.raises(ValueError, match="finite"):
        build_region_masks(tmp_path, tmp_path / "unused", low_gradient_threshold=float("nan"))
