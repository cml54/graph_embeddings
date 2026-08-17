"""Negative-sampling shape/index correctness — see DESIGN.md § Testing strategy."""
import torch

from graph_embeddings.config.schema import CorruptSide
from graph_embeddings.loaders.factory import NegativeSampler


def test_num_negatives_and_shape():
    head = torch.tensor([0, 1, 2])
    rel = torch.tensor([0, 0, 1])
    tail = torch.tensor([3, 4, 5])
    sampler = NegativeSampler(
        num_nodes=10,
        num_negatives=2,
        corrupt=CorruptSide.BOTH,
        generator=torch.Generator().manual_seed(0),
    )

    neg_head, neg_rel, neg_tail = sampler.sample(head, rel, tail)
    assert neg_head.numel() == neg_rel.numel() == neg_tail.numel() == 6
    assert torch.equal(neg_rel, rel.repeat(2))  # relation is never corrupted


def test_corrupt_head_only_leaves_tail_unchanged():
    head = torch.tensor([0, 1])
    rel = torch.tensor([0, 0])
    tail = torch.tensor([3, 4])
    sampler = NegativeSampler(
        num_nodes=10,
        num_negatives=1,
        corrupt=CorruptSide.HEAD,
        generator=torch.Generator().manual_seed(0),
    )

    _, _, neg_tail = sampler.sample(head, rel, tail)
    assert torch.equal(neg_tail, tail)


def test_corrupt_tail_only_leaves_head_unchanged():
    head = torch.tensor([0, 1])
    rel = torch.tensor([0, 0])
    tail = torch.tensor([3, 4])
    sampler = NegativeSampler(
        num_nodes=10,
        num_negatives=1,
        corrupt=CorruptSide.TAIL,
        generator=torch.Generator().manual_seed(0),
    )

    neg_head, _, _ = sampler.sample(head, rel, tail)
    assert torch.equal(neg_head, head)
