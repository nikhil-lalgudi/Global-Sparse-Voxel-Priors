from __future__ import annotations

import random

import numpy as np
import torch

from global_prior.checkpoint import (
    instantiate_checkpoint_model,
    load_checkpoint_payload,
    load_prior_checkpoint,
    restore_training_state,
    save_checkpoint,
)
from global_prior.data.normalization import SceneNormalizationStats
from global_prior.models import PerTokenMLPBaseline


def _normalization() -> SceneNormalizationStats:
    return SceneNormalizationStats(
        density_mean=torch.tensor(0.25),
        density_std=torch.tensor(1.5),
        evidence_lower=torch.tensor([0.0, -1.0]),
        evidence_upper=torch.tensor([1.0, 2.0]),
        evidence_names=("visibility_count", "photo_residual_mean"),
        visibility_columns=(0,),
        visibility_scale=torch.tensor([8.0, 1.0]),
        level_min=1,
        level_max=5,
        log_size_mean=torch.tensor(-2.0),
        log_size_std=torch.tensor(0.5),
    )


def test_checkpoint_round_trip_restores_model_runtime_and_all_rngs(tmp_path) -> None:
    random.seed(4)
    np.random.seed(4)
    torch.manual_seed(4)
    model_kwargs = {
        "input_dim": 4,
        "hidden_dim": 8,
        "num_blocks": 1,
        "max_levels": 8,
        "delta_max": 0.25,
        "predict_normals": False,
        "dropout": 0.0,
        "confidence_fusion": "full",
    }
    model = PerTokenMLPBaseline(**model_kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    # Populate Adam moments, not merely parameter-group metadata.
    sum(parameter.square().sum() for parameter in model.parameters()).backward()
    optimizer.step()
    scheduler.step()
    generator = torch.Generator().manual_seed(991)
    destination = tmp_path / "nested" / "latest.pt"
    save_checkpoint(
        destination,
        model=model,
        model_kind="mlp",
        model_kwargs=model_kwargs,
        input_dim=4,
        feature_names=("a", "b", "c", "d"),
        evidence_names=("visibility_count", "photo_residual_mean"),
        mask_names=("has_visibility", "is_surface_candidate"),
        normalization_stats=_normalization(),
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=3,
        batch_in_epoch=7,
        global_step=19,
        best_metrics={"val/grid_mae": 0.12},
        config={"name": "checkpoint-test"},
        data_generator=generator,
    )
    expected_python = random.random()
    expected_numpy = float(np.random.rand())
    expected_torch = torch.rand(3)
    expected_generator = torch.rand(3, generator=generator)

    random.seed(100)
    np.random.seed(100)
    torch.manual_seed(100)
    payload = load_checkpoint_payload(destination)
    assert payload["rng_state"]["numpy"]["keys"].dtype == torch.int64
    restored_model, _ = instantiate_checkpoint_model(payload)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=9e-2)
    restored_scheduler = torch.optim.lr_scheduler.LambdaLR(restored_optimizer, lambda step: 1.0)
    restored_generator = torch.Generator().manual_seed(1)
    state = restore_training_state(
        payload,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        data_generator=restored_generator,
    )

    assert state.epoch == 3 and state.batch_in_epoch == 7 and state.global_step == 19
    assert state.best_metrics == {"val/grid_mae": 0.12}
    assert random.random() == expected_python
    assert float(np.random.rand()) == expected_numpy
    assert torch.equal(torch.rand(3), expected_torch)
    assert torch.equal(torch.rand(3, generator=restored_generator), expected_generator)
    for expected, actual in zip(model.parameters(), restored_model.parameters(), strict=True):
        assert torch.equal(expected, actual)
    assert restored_optimizer.state_dict()["state"]

    loaded = load_prior_checkpoint(destination)
    assert loaded.feature_names == ("a", "b", "c", "d")
    assert loaded.evidence_names == ("visibility_count", "photo_residual_mean")
    assert loaded.normalizer is not None
    assert not loaded.model.training
    assert not any(parameter.requires_grad for parameter in loaded.model.parameters())


def test_checkpoint_rejects_feature_width_mismatch(tmp_path) -> None:
    model = PerTokenMLPBaseline(4, hidden_dim=8, num_blocks=1)
    try:
        save_checkpoint(
            tmp_path / "bad.pt",
            model=model,
            model_kind="mlp",
            model_kwargs={"input_dim": 4, "hidden_dim": 8, "num_blocks": 1},
            input_dim=4,
            feature_names=("only", "three", "names"),
        )
    except ValueError as error:
        assert "feature_names" in str(error)
    else:  # pragma: no cover - assertion gives a clearer failure than pytest.raises internals.
        raise AssertionError("schema mismatch was accepted")
