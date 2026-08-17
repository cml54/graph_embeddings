"""Real negative-sampling logic — see DESIGN.md § DataLoader & negative
sampling for why this can't be a thin wrapper over PyG's `KGEModel.loader()`
(it only batches positives; `random_sample()` is a fixed one-negative,
50/50-split scheme, neither configurable).
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from ..config.schema import CorruptSide, DataLoaderConfig


class NegativeSampler:
    """Vectorized negative-triple generation — see DESIGN.md's algorithm.

    `num_negatives` corrupted triples per positive; `corrupt` selects which
    side each negative replaces (`head`/`tail`: always that side; `both`: an
    independent 50/50 coin flip per negative, the standard TransE protocol —
    Bordes et al., 2013). Negatives are **not** checked against the
    true-triple set — see DESIGN.md for why that's deliberate.
    """

    def __init__(
        self,
        num_nodes: int,
        num_negatives: int,
        corrupt: CorruptSide,
        generator: torch.Generator,
    ):
        self.num_nodes = num_nodes
        self.num_negatives = num_negatives
        self.corrupt = corrupt
        self.generator = generator

    def sample(self, head: Tensor, rel: Tensor, tail: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch_size = head.numel()
        n = self.num_negatives * batch_size

        neg_head = head.repeat(self.num_negatives)
        neg_rel = rel.repeat(self.num_negatives)
        neg_tail = tail.repeat(self.num_negatives)

        random_ids = torch.randint(0, self.num_nodes, (n,), generator=self.generator)

        if self.corrupt is CorruptSide.HEAD:
            corrupt_head_mask = torch.ones(n, dtype=torch.bool)
        elif self.corrupt is CorruptSide.TAIL:
            corrupt_head_mask = torch.zeros(n, dtype=torch.bool)
        else:  # both — independent 50/50 coin flip per negative
            corrupt_head_mask = torch.rand(n, generator=self.generator) < 0.5

        neg_head = torch.where(corrupt_head_mask, random_ids, neg_head)
        neg_tail = torch.where(corrupt_head_mask, neg_tail, random_ids)

        return neg_head, neg_rel, neg_tail


class _TripleDataset(Dataset):
    def __init__(self, head: Tensor, rel: Tensor, tail: Tensor):
        self.head, self.rel, self.tail = head, rel, tail

    def __len__(self) -> int:
        return self.head.numel()

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.head[idx], self.rel[idx], self.tail[idx]


def _worker_init_fn(worker_id: int, base_seed: int) -> None:
    """Give each DataLoader worker its own seed-derived generator rather than
    inheriting the main process's RNG state — see DESIGN.md § DataLoader &
    negative sampling.
    """
    torch.manual_seed(base_seed + worker_id)


def build_loader(
    cfg: DataLoaderConfig,
    triples: tuple[Tensor, Tensor, Tensor],
    num_nodes: int,
    seed: int,
    rank: int = 0,
) -> tuple[DataLoader, NegativeSampler]:
    """Positive-triple DataLoader plus the `NegativeSampler` the trainer calls
    per batch. `seed` should be `training.seed + rank` under DDP (rank 0
    otherwise) — see DESIGN.md § Multi-GPU training.
    """
    head, rel, tail = triples
    dataset = _TripleDataset(head, rel, tail)
    effective_seed = seed + rank

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle,
        num_workers=cfg.num_workers,
        worker_init_fn=(
            (lambda wid: _worker_init_fn(wid, effective_seed)) if cfg.num_workers > 0 else None
        ),
        generator=torch.Generator().manual_seed(effective_seed),
    )
    sampler = NegativeSampler(
        num_nodes=num_nodes,
        num_negatives=cfg.negative_sampling.num_negatives,
        corrupt=cfg.negative_sampling.corrupt,
        generator=torch.Generator().manual_seed(effective_seed),
    )
    return loader, sampler
