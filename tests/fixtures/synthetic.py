"""Generates the toy KG fixture used by unit + integration tests — no
download. 20 entities / 3 relations / ~60 triples, with hand-injected edge
cases (an isolated node, a node with only one relation, a duplicate triple)
real datasets won't reliably contain. See DESIGN.md § Test datasets.
"""
from __future__ import annotations

import torch
from torch_geometric.data import Data

NUM_NODES = 20
NUM_RELATIONS = 3
ISOLATED_NODE = 19  # never referenced by any edge
SINGLE_RELATION_NODE = 18  # appears in exactly one edge, relation 0


def make_synthetic_graph(seed: int = 0) -> Data:
    generator = torch.Generator().manual_seed(seed)
    num_base_edges = 55

    # sample base edges only from [0, 18) so nodes 18/19 stay reserved for the
    # hand-injected cases below
    heads = torch.randint(0, SINGLE_RELATION_NODE, (num_base_edges,), generator=generator)
    tails = torch.randint(0, SINGLE_RELATION_NODE, (num_base_edges,), generator=generator)
    rels = torch.randint(0, NUM_RELATIONS, (num_base_edges,), generator=generator)

    # node 18: exactly one edge, exactly one relation
    single_relation_head = torch.tensor([SINGLE_RELATION_NODE])
    single_relation_tail = torch.tensor([0])
    single_relation_rel = torch.tensor([0])

    # a duplicate of the first base edge
    duplicate_head, duplicate_tail, duplicate_rel = heads[:1], tails[:1], rels[:1]

    head_index = torch.cat([heads, single_relation_head, duplicate_head])
    tail_index = torch.cat([tails, single_relation_tail, duplicate_tail])
    edge_type = torch.cat([rels, single_relation_rel, duplicate_rel])

    return Data(
        edge_index=torch.stack([head_index, tail_index]),
        edge_type=edge_type,
        num_nodes=NUM_NODES,
        num_relations=NUM_RELATIONS,
    )
