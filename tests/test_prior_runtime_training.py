from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from global_prior.config import (
    ExperimentConfig,
    LossConfig,
    MaskingConfig,
    ModelConfig,
    OptimizerConfig,
    StateCorruptionConfig,
    TrainingConfig,
)
from global_prior.data.scene_format import VoxelScene
from global_prior.evaluate_prior import run_evaluation
from global_prior.integration.evidence import DEFAULT_EVIDENCE_FIELDS
from global_prior.train_prior import _discover_files, run_training


MASK_NAMES = (
    "has_normal",
    "has_depth_prior",
    "has_multiview",
    "has_visibility",
    "is_surface_candidate",
    "is_inside_bound",
)


def _scene(scene_id: str, target_offset: float = 0.08) -> VoxelScene:
    logits = torch.linspace(-1.0, 1.0, 8).unsqueeze(-1)
    return VoxelScene(
        scene_id=scene_id,
        iteration=1,
        scene_center=torch.zeros(3),
        scene_extent=torch.ones(1),
        octpath=torch.zeros(1, 1, dtype=torch.long),
        octlevel=torch.ones(1, 1, dtype=torch.long),
        vox_center=torch.zeros(1, 3),
        vox_size=torch.full((1, 1), 0.5),
        vox_key=torch.arange(8).reshape(1, 8),
        grid_pts_key=torch.tensor(
            [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        ),
        geo_grid_logits=logits,
        sh0=torch.zeros(1, 3),
        sh_summary=torch.zeros(1, 8),
        token_evidence=torch.zeros(1, len(DEFAULT_EVIDENCE_FIELDS)),
        valid_masks=torch.ones(1, len(MASK_NAMES), dtype=torch.bool),
        parent_index=torch.full((1,), -1, dtype=torch.long),
        coarse_ancestor_index=torch.zeros(1, dtype=torch.long),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        edge_attr=torch.empty(0, 8),
        target_geo_grid_logits=logits + target_offset,
        target_normals=torch.tensor([[1.0, 0.0, 0.0]]),
        voxel_normals=torch.tensor([[1.0, 0.0, 0.0]]),
        edge_type=torch.empty(0, dtype=torch.long),
        evidence_names=DEFAULT_EVIDENCE_FIELDS,
        mask_names=MASK_NAMES,
        metadata={"num_cameras": 8},
    )


def _config(root: Path, epochs: int = 6) -> ExperimentConfig:
    return ExperimentConfig(
        name="synthetic_cpu_overfit",
        model=ModelConfig(
            input_dim=0,
            hidden_dim=8,
            local_blocks=0,
            refinement_blocks=0,
            global_blocks=0,
            attention_heads=1,
            mlp_expansion=2,
            dropout=0.0,
            max_global_tokens=4,
            max_delta=0.5,
            auxiliary_normal=False,
            global_reasoning=False,
        ),
        loss=LossConfig(
            lambda_grid=1.0,
            lambda_normal=0.0,
            lambda_delta=0.001,
            lambda_gate=0.05,
            lambda_unc=0.0,
            lambda_inv=0.0,
        ),
        optimizer=OptimizerConfig(
            learning_rate=0.02,
            weight_decay=0.0,
            warmup_steps=0,
            gradient_clip=1.0,
        ),
        training=TrainingConfig(
            train_dirs=[str(root / "train")],
            val_dirs=[str(root / "val")],
            output_dir=str(root / "output"),
            epochs=epochs,
            batch_size=1,
            gradient_accumulation=1,
            precision="fp32",
            device="cpu",
            validate_every=1,
            save_every=epochs,
            seed=23,
            deterministic=True,
        ),
        masking=MaskingConfig(enabled=False),
        state_corruption=StateCorruptionConfig(enabled=False),
    )


def test_cpu_one_scene_training_checkpoint_and_evaluation_smoke(tmp_path) -> None:
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    _scene("train").save(tmp_path / "train" / "scene.pt")
    _scene("val").save(tmp_path / "val" / "scene.pt")
    config = _config(tmp_path)

    result = run_training(config, command=["synthetic-test"])
    output = Path(result["output_dir"])
    assert result["global_step"] == config.training.epochs
    assert (output / "latest.pt").is_file()
    assert (output / "best.pt").is_file()
    assert (output / "run_manifest.json").is_file()
    records = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert len(records) == config.training.epochs
    assert records[-1]["val/grid_mae"] < records[0]["val/grid_mae"]

    metrics = run_evaluation(
        config,
        checkpoint=output / "best.pt",
        output_path=output / "heldout.json",
        command=["synthetic-eval"],
    )
    assert {"val/grid_mae", "val/gate_auroc", "val/calibration_ece"} <= metrics.keys()
    assert torch.isfinite(torch.tensor(metrics["val/grid_mae"]))
    assert (output / "heldout.json").is_file()
    assert (output / "evaluation_manifest.json").is_file()

    baseline_metrics = run_evaluation(
        config,
        baseline="no_prior",
        output_path=output / "baseline_no_prior.json",
        command=["synthetic-baseline-eval"],
    )
    assert baseline_metrics["val/grid_mae"] == pytest.approx(0.08, abs=1e-6)


def test_training_reports_empty_data_clearly(tmp_path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no voxel-scene"):
        _discover_files([str(empty)])
