"""ScoringModel — the contract every `@register_model` class must satisfy.

Deliberately not named `KGEModel`: PyG's own
`torch_geometric.nn.kge.base.KGEModel` is imported directly in the same files
(see `transe.py`), and two same-named classes in one codebase is exactly the
confusion this name avoids. See DESIGN.md § Model layer.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor


class ScoringModel(ABC):
    """Contract every `@register_model` class must satisfy.

    `score()` is what the trainer's margin ranking loss and
    `training/metrics.py`'s ranking both call directly — neither reuses PyG's
    higher-level `loss()`/`test()`, which assume a fixed one-negative sampling
    scheme and raw tail-only ranking respectively. See DESIGN.md § DataLoader &
    negative sampling and § Evaluation.
    """

    @abstractmethod
    def score(self, head_index: Tensor, rel_type: Tensor, tail_index: Tensor) -> Tensor:
        """Return a score per (head, rel, tail) triple, shape `[batch]`."""
        raise NotImplementedError
