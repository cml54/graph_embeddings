"""Device resolution — phase 2 of Configuration (needs `torch`, so it can't
live in `config/loader.py`'s phase-1 pure validation). See DESIGN.md §
Configuration.
"""
from __future__ import annotations

import torch

from ..config.errors import ConfigError
from ..config.schema import DeviceChoice


def resolve_device(choice: DeviceChoice) -> torch.device:
    if choice is DeviceChoice.AUTO:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice is DeviceChoice.CUDA:
        if not torch.cuda.is_available():
            raise ConfigError(
                "training.device: cuda requested but torch.cuda.is_available() "
                "is False — use device: cpu or device: auto"
            )
        return torch.device("cuda")
    return torch.device("cpu")
