"""Initialize random seeds for a DefectVision run."""

import operator
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy's global RNG and PyTorch on CPU and all CUDA devices."""
    seed = operator.index(seed)
    if not 0 <= seed < 2**32:
        raise ValueError('seed must be in [0, 2**32) for NumPy')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
