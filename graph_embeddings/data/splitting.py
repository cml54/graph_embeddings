"""train/val/test edge split — from the file's own masks when present,
otherwise a random split at `data.split`'s fractions and seed. See DESIGN.md §
Data layer.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..config.schema import SplitConfig
from .io import LoadedGraph


@dataclass
class TripleSplit:
    train: tuple[Tensor, Tensor, Tensor]
    val: tuple[Tensor, Tensor, Tensor]
    test: tuple[Tensor, Tensor, Tensor]


def split_triples(graph: LoadedGraph, split_cfg: SplitConfig) -> TripleSplit:
    head, rel, tail = graph.triples()

    if graph.has_masks:
        # the file's own split is authoritative; config's split block is ignored
        return TripleSplit(
            train=(head[graph.train_mask], rel[graph.train_mask], tail[graph.train_mask]),
            val=(head[graph.val_mask], rel[graph.val_mask], tail[graph.val_mask]),
            test=(head[graph.test_mask], rel[graph.test_mask], tail[graph.test_mask]),
        )

    generator = torch.Generator().manual_seed(split_cfg.seed)
    num_edges = head.numel()
    perm = torch.randperm(num_edges, generator=generator)

    num_train = int(round(split_cfg.train * num_edges))
    num_val = int(round(split_cfg.val * num_edges))

    train_idx = perm[:num_train]
    val_idx = perm[num_train : num_train + num_val]
    test_idx = perm[num_train + num_val :]

    def _select(idx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return head[idx], rel[idx], tail[idx]

    return TripleSplit(train=_select(train_idx), val=_select(val_idx), test=_select(test_idx))
