"""seed_everything(): the one place Python/NumPy/Torch (CPU and CUDA) RNGs get
seeded — see DESIGN.md § Training. Called once at startup; `--resume` restores
saved RNG state afterward instead (see `training/trainer.py::Trainer.resume`).
"""
from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
