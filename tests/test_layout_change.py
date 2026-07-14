import torch

from global_prior.integration.evidence import EvidenceBuffer


def test_evidence_transfers_by_octree_identity_and_initializes_child_from_parent() -> None:
    old_keys = torch.tensor([[10, 2], [20, 2]])
    evidence = EvidenceBuffer(fields=("max_w", "recently_subdivided"), momentum=0.5)
    evidence.initialize(old_keys, signature=1)
    evidence.update({"max_w": torch.tensor([0.25, 0.75])})

    new_keys = torch.tensor([[10, 2], [30, 3], [40, 2]])
    matched = evidence.on_layout_change(
        new_keys,
        parent_index=torch.tensor([-1, 0, -1]),
        signature=2,
    )
    assert matched == 1
    assert evidence.signature == 2
    assert torch.allclose(evidence.values["max_w"][:, 0], torch.tensor([0.25, 0.25, 0.0]))
    assert evidence.values["recently_subdivided"][1].item() == 1.0
    assert evidence.valid["recently_subdivided"][1].item()


def test_nonfinite_evidence_does_not_poison_existing_ema() -> None:
    evidence = EvidenceBuffer(fields=("max_w",), momentum=0.5)
    evidence.initialize(torch.tensor([[1, 1]]))
    evidence.update({"max_w": torch.tensor([0.5])})
    evidence.update({"max_w": torch.tensor([float("nan")])})
    assert evidence.values["max_w"].item() == 0.5
    assert evidence.valid["max_w"].item()


def test_evidence_sidecar_round_trip_is_weights_only_and_cpu_safe(tmp_path) -> None:
    source = EvidenceBuffer(fields=("max_w", "photo_residual_mean"), momentum=0.8)
    source.initialize(torch.tensor([[1, 2], [3, 4]]), signature=(2, 8))
    source.update({"max_w": torch.tensor([0.2, 0.7])})
    path = source.save(tmp_path / "iter005000_evidence.pt")

    restored = EvidenceBuffer(fields=source.fields)
    restored.load(path)
    assert torch.equal(restored.keys, source.keys)
    assert torch.equal(restored.values["max_w"], source.values["max_w"])
    assert torch.equal(restored.valid["max_w"], source.valid["max_w"])
    assert not restored.field_valid("photo_residual_mean").any()


def test_evidence_columns_allocate_only_when_observed() -> None:
    evidence = EvidenceBuffer(fields=("max_w", "photo_residual_mean"))
    evidence.initialize(torch.tensor([[1, 1], [2, 1]]))
    assert evidence.values == {} and evidence.valid == {}
    assert not evidence.tensor().any()
    evidence.update({"max_w": torch.tensor([0.2, 0.4])})
    assert set(evidence.values) == {"max_w"}
    assert not evidence.field_valid("photo_residual_mean").any()
