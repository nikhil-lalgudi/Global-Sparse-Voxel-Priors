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
