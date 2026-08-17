"""Filter-index correctness — see DESIGN.md § Testing strategy."""
import torch

from graph_embeddings.training.metrics import FilterIndex


def test_filter_index_groups_by_head_rel_and_rel_tail():
    head = torch.tensor([0, 0, 1])
    rel = torch.tensor([0, 0, 0])
    tail = torch.tensor([1, 2, 2])

    index = FilterIndex.build(head, rel, tail)
    assert index.tails_seen[(0, 0)] == {1, 2}
    assert index.heads_seen[(0, 2)] == {0, 1}
