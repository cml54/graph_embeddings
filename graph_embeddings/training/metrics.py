"""Filtered/raw bidirectional ranking — MRR and Hits@k. See DESIGN.md §
Evaluation for the full protocol and why PyG's `KGEModel.test()` (raw,
tail-only) isn't reused as-is.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import Tensor

from ..models.base import ScoringModel


@dataclass
class FilterIndex:
    tails_seen: dict[tuple[int, int], set[int]]
    heads_seen: dict[tuple[int, int], set[int]]

    @classmethod
    def build(cls, head: Tensor, rel: Tensor, tail: Tensor) -> "FilterIndex":
        """Built once, before evaluation starts, from *all* triples (train +
        val + test combined) — filtering only within the split under test
        would under-count legitimate corruptions from other splits.
        """
        tails_seen: dict[tuple[int, int], set[int]] = defaultdict(set)
        heads_seen: dict[tuple[int, int], set[int]] = defaultdict(set)
        for h, r, t in zip(head.tolist(), rel.tolist(), tail.tolist()):
            tails_seen[(h, r)].add(t)
            heads_seen[(r, t)].add(h)
        return cls(tails_seen=tails_seen, heads_seen=heads_seen)


@dataclass
class EvalResult:
    mrr: float
    hits_at: dict[int, float]


def _rank_side(
    model: ScoringModel,
    a: int,
    b: int,
    target: int,
    num_nodes: int,
    eval_batch_size: int,
    known: set[int] | None,
    score_fn,
) -> int:
    """Score every candidate entity in chunks of `eval_batch_size`, optionally
    masking known true entities (other than the target) to -inf, and return
    the 1-indexed rank of `target` in descending-score order.
    """
    scores = torch.empty(num_nodes)
    for start in range(0, num_nodes, eval_batch_size):
        end = min(start + eval_batch_size, num_nodes)
        candidates = torch.arange(start, end)
        scores[start:end] = score_fn(a, b, candidates)

    if known:
        mask_idx = torch.tensor(sorted(known - {target}), dtype=torch.long)
        if mask_idx.numel() > 0:
            scores[mask_idx] = float("-inf")

    order = torch.argsort(scores, descending=True)
    return int((order == target).nonzero(as_tuple=True)[0].item()) + 1


def evaluate(
    model: ScoringModel,
    eval_triples: tuple[Tensor, Tensor, Tensor],
    filter_index: FilterIndex,
    num_nodes: int,
    filtered: bool,
    eval_batch_size: int,
    ks: tuple[int, ...] = (1, 3, 10),
) -> EvalResult:
    head, rel, tail = eval_triples
    ranks: list[int] = []

    def tail_score(h: int, r: int, candidates: Tensor) -> Tensor:
        h_t = torch.full_like(candidates, h)
        r_t = torch.full_like(candidates, r)
        return model.score(h_t, r_t, candidates)

    def head_score(r: int, t: int, candidates: Tensor) -> Tensor:
        r_t = torch.full_like(candidates, r)
        t_t = torch.full_like(candidates, t)
        return model.score(candidates, r_t, t_t)

    with torch.no_grad():
        for h, r, t in zip(head.tolist(), rel.tolist(), tail.tolist()):
            known_tails = filter_index.tails_seen.get((h, r)) if filtered else None
            ranks.append(
                _rank_side(model, h, r, t, num_nodes, eval_batch_size, known_tails, tail_score)
            )

            known_heads = filter_index.heads_seen.get((r, t)) if filtered else None
            ranks.append(
                _rank_side(model, r, t, h, num_nodes, eval_batch_size, known_heads, head_score)
            )

    ranks_t = torch.tensor(ranks, dtype=torch.float)
    mrr = float((1.0 / ranks_t).mean().item())
    hits_at = {k: float((ranks_t <= k).float().mean().item()) for k in ks}
    return EvalResult(mrr=mrr, hits_at=hits_at)
