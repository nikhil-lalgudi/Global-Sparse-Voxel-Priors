from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from global_prior.data.scene_format import VoxelScene
from tools.collect_results import csv_text, load_records, markdown_text, table_columns
from tools.corrupt_dataset import corrupt_dataset, load_corruption_config
from tools.visualize_corrections import correction_per_voxel, robust_value_range
from tools.visualize_gates import (
    gate_per_voxel,
    prediction_tensor,
    save_scatter_plot,
    write_scalar_ply,
)


def _write_image(path: Path, offset: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[:18, :24]
    image = np.stack(
        [
            (xx * 9 + offset) % 256,
            (yy * 13 + offset) % 256,
            ((xx + yy) * 7 + offset) % 256,
        ],
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(image, mode="RGB").save(path)


def _write_corruption_config(path: Path) -> None:
    path.write_text(
        """name: test_all
severity: 2
corruptions:
  - {type: exposure, stops: [-0.25, 0.25], probability: 1.0}
  - {type: gamma, range: [0.8, 1.2], probability: 1.0}
  - {type: white_balance, range: [0.9, 1.1], probability: 1.0}
  - {type: contrast, range: [0.4, 0.6], probability: 1.0}
  - {type: spatial_shadow, strength: [0.1, 0.2], probability: 1.0}
  - type: texture_attenuation
    blend: [0.3, 0.5]
    region_fraction: [0.2, 0.3]
    probability: 1.0
  - {type: specular_overlay, amplitude: [0.05, 0.1], probability: 1.0}
""",
        encoding="utf-8",
    )


def test_corrupt_dataset_is_recursive_replayable_and_preserves_other_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    first = source / "images" / "view.png"
    second = source / "images" / "nested" / "view2.png"
    mask = source / "masks" / "mask.png"
    _write_image(first, 0)
    _write_image(second, 20)
    _write_image(mask, 40)
    metadata = source / "sparse" / "cameras.bin"
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes(b"camera-calibration\x00\x01")
    config = tmp_path / "corruption.yaml"
    _write_corruption_config(config)

    output = tmp_path / "corrupted_a"
    manifest = corrupt_dataset(source, output, config, seed=1729)
    assert manifest["num_images"] == 2
    assert [entry["path"] for entry in manifest["images"]] == [
        "images/nested/view2.png",
        "images/view.png",
    ]
    assert len({entry["seed"] for entry in manifest["images"]}) == 2
    for entry in manifest["images"]:
        parameters = entry["parameters"]
        assert entry["applied"]
        assert {
            "exposure_stops",
            "gamma",
            "white_balance",
            "contrast",
            "shadows",
            "texture_regions",
            "speculars",
        }.issubset(parameters)
        assert -0.25 <= parameters["exposure_stops"] <= 0.25
        assert entry["record"]["seed"] == entry["seed"]
    assert (output / "sparse" / "cameras.bin").read_bytes() == metadata.read_bytes()
    assert (output / "masks" / "mask.png").read_bytes() == mask.read_bytes()
    assert (output / "images" / "view.png").read_bytes() != first.read_bytes()
    on_disk = json.loads((output / "corruption_manifest.json").read_text(encoding="utf-8"))
    assert on_disk["images"] == manifest["images"]

    repeated = tmp_path / "corrupted_b"
    second_manifest = corrupt_dataset(source, repeated, config, seed=1729)
    assert second_manifest["images"] == manifest["images"]
    assert (repeated / "images" / "view.png").read_bytes() == (
        output / "images" / "view.png"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        corrupt_dataset(source, output, config, seed=1729)
    with pytest.raises(ValueError, match="non-overlapping"):
        corrupt_dataset(source, source / "bad-output", config, seed=1729)


def test_committed_corruption_suite_covers_all_severities() -> None:
    root = Path(__file__).resolve().parents[1] / "cfg" / "corruption"
    observed: dict[str, set[int]] = {"illumination": set(), "textureless": set(), "combined": set()}
    for path in sorted(root.glob("*.yaml")):
        raw, config = load_corruption_config(path)
        family = str(raw["name"]).split("_l", 1)[0]
        if family in observed:
            observed[family].add(config.severity)
    assert observed == {
        "illumination": {1, 2, 3},
        "textureless": {1, 2, 3},
        "combined": {1, 2, 3},
    }


def _scene() -> VoxelScene:
    return VoxelScene(
        scene_id="tiny",
        iteration=5,
        scene_center=torch.zeros(3),
        scene_extent=torch.ones(1),
        octpath=torch.tensor([[0], [1]], dtype=torch.long),
        octlevel=torch.ones(2, 1, dtype=torch.long),
        vox_center=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.5, -0.5]]),
        vox_size=torch.ones(2, 1),
        vox_key=torch.arange(8).repeat(2, 1),
        grid_pts_key=torch.arange(8, dtype=torch.long)[:, None],
        geo_grid_logits=torch.zeros(8, 1),
        sh0=torch.zeros(2, 3),
        sh_summary=torch.zeros(2, 1),
        token_evidence=torch.zeros(2, 0),
        valid_masks=torch.ones(2, 1, dtype=torch.bool),
        parent_index=torch.full((2,), -1, dtype=torch.long),
        coarse_ancestor_index=torch.arange(2),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        edge_attr=torch.empty(0, 0),
    )


def test_gate_and_correction_visualizers_emit_headless_plot_and_ply(tmp_path: Path) -> None:
    scene = _scene()
    key, selected = prediction_tensor(
        {"outputs": {"fused_gate": torch.tensor([[0.2], [0.8]])}}
    )
    assert key == "outputs.fused_gate"
    gates = gate_per_voxel(selected, scene)
    assert gates.tolist() == pytest.approx([0.2, 0.8])

    delta = torch.tensor([[1.0] * 8, [-2.0] * 8])
    magnitude = correction_per_voxel(delta, scene, reduction="mean_abs")
    signed = correction_per_voxel(delta, scene, reduction="signed_mean")
    assert magnitude.tolist() == [1.0, 2.0]
    assert signed.tolist() == [1.0, -2.0]
    assert robust_value_range(signed, signed=True)[0] < 0

    plot = tmp_path / "gates.png"
    ply = tmp_path / "gates.ply"
    save_scatter_plot(
        plot,
        scene.vox_center,
        gates,
        title="tiny gates",
        label="gate",
        value_range=(0.0, 1.0),
    )
    write_scalar_ply(
        ply,
        scene.vox_center,
        gates,
        property_name="gate",
        value_range=(0.0, 1.0),
    )
    assert plot.stat().st_size > 1_000
    ply_text = ply.read_text(encoding="utf-8")
    assert "element vertex 2" in ply_text
    assert "property float gate" in ply_text


def test_collect_results_unions_columns_and_marks_missing_values(tmp_path: Path) -> None:
    run = tmp_path / "run.json"
    run.write_text(
        json.dumps({"run_name": "prior", "metrics": {"PSNR": 31.25, "SSIM": 0.91}}),
        encoding="utf-8",
    )
    evaluation = tmp_path / "results.json"
    evaluation.write_text(
        json.dumps(
            {
                "baseline": {"PSNR": 29.0, "LPIPS": 0.2},
                "ours|full": {"PSNR": 32.0, "SSIM": 0.93},
            }
        ),
        encoding="utf-8",
    )
    rows = load_records([tmp_path])
    assert len(rows) == 3
    columns = table_columns(rows)
    rendered_csv = csv_text(rows, columns=columns)
    parsed = list(csv.DictReader(io.StringIO(rendered_csv)))
    assert len(parsed) == 3
    assert any(row["LPIPS"] == "NA" for row in parsed)
    assert any(row["SSIM"] == "NA" for row in parsed)
    rendered_markdown = markdown_text(rows, columns=columns)
    assert "NA" in rendered_markdown
    assert "ours\\|full" in rendered_markdown
