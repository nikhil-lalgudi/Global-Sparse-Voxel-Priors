from pathlib import Path

import yaml

from global_prior.config import load_config


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "cfg" / "global_prior" / "train_mvp.yaml"
ABLATIONS = ROOT / "cfg" / "global_prior" / "ablations"


def test_a2_through_a6_overlays_encode_the_ordered_ablation() -> None:
    expected = {
        "a2_global_no_gate": ("no_gating", False, 0.0, 0.0, 1),
        "a3_global_gate": ("learned_only", False, 0.0, 0.0, 1),
        "a4_structured_masks": ("learned_only", False, 0.0, 0.0, 7),
        "a5_invariance": ("learned_only", True, 0.1, 0.0, 7),
        "a6_uncertainty": ("full", True, 0.1, 0.05, 7),
    }
    for name, values in expected.items():
        config = load_config([BASE, ABLATIONS / f"{name}.yaml"])
        fusion, corruption, invariance, uncertainty, family_count = values
        assert config.name == name
        assert config.metadata["confidence_fusion"] == fusion
        assert config.state_corruption.enabled is corruption
        assert config.loss.lambda_inv == invariance
        assert config.loss.lambda_unc == uncertainty
        assert len(config.masking.families) == family_count


def test_a7_disables_reconstruction_voxel_dropout() -> None:
    with (ABLATIONS / "a7_no_voxel_dropout.yaml").open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    assert document == {"regularizer": {"voxel_dropout_min": 1.0}}


def test_local_and_global_mvp_share_losses_masks_and_fusion() -> None:
    local = load_config(ROOT / "cfg" / "global_prior" / "train_local.yaml")
    global_mvp = load_config(BASE)
    assert local.loss == global_mvp.loss
    assert local.masking == global_mvp.masking
    assert local.metadata["confidence_fusion"] == "learned_only"
    assert global_mvp.metadata["confidence_fusion"] == "learned_only"
    a2 = load_config([BASE, ABLATIONS / "a2_global_no_gate.yaml"])
    assert a2.loss.lambda_gate == 0.0
