import random

import numpy as np
import torch

from global_prior.utils import seed_everything


def _sample() -> tuple[float, float, torch.Tensor]:
    return random.random(), float(np.random.rand()), torch.rand(5)


def test_seed_everything_reproduces_python_numpy_and_torch() -> None:
    seed_everything(1729)
    first = _sample()
    seed_everything(1729)
    second = _sample()
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])
