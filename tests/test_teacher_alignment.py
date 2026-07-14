import torch

from global_prior.data.scene_format import VoxelScene
from global_prior.integration.teacher import align_teacher_to_scene


def _scene(grid_keys, logits, vox_key):
    n = vox_key.shape[0]
    return VoxelScene(
        scene_id="synthetic",
        iteration=1,
        scene_center=torch.zeros(3),
        scene_extent=torch.ones(1),
        octpath=torch.tensor([[0]], dtype=torch.long),
        octlevel=torch.tensor([[1]], dtype=torch.long),
        vox_center=torch.zeros(n, 3),
        vox_size=torch.ones(n, 1) * 0.5,
        vox_key=vox_key,
        grid_pts_key=grid_keys,
        geo_grid_logits=logits,
        sh0=torch.zeros(n, 3),
        sh_summary=torch.zeros(n, 8),
        token_evidence=torch.zeros(n, 0),
        valid_masks=torch.ones(n, 6, dtype=torch.bool),
        parent_index=torch.full((n,), -1, dtype=torch.long),
        coarse_ancestor_index=torch.zeros(n, dtype=torch.long),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        edge_attr=torch.empty(0, 8),
    )


def test_teacher_alignment_joins_xyz_keys_not_row_positions() -> None:
    keys = torch.tensor(
        [[0, 0, 0], [0, 0, 32768], [0, 32768, 0], [0, 32768, 32768],
         [32768, 0, 0], [32768, 0, 32768], [32768, 32768, 0], [32768, 32768, 32768]]
    )
    links = torch.arange(8).reshape(1, 8)
    teacher = _scene(keys.flip(0), torch.arange(8.0).flip(0)[:, None], links.flip(1))
    student = _scene(keys, torch.zeros(8, 1), links)
    aligned = align_teacher_to_scene(student, teacher, interpolate_missing=False)
    assert aligned.valid.all()
    assert aligned.exact.all()
    assert torch.equal(aligned.target_logits[:, 0], torch.arange(8.0))
