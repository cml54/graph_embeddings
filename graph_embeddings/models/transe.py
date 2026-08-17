"""Registers PyG's own TransE under the config-facing name "transe". No new
scoring math — see DESIGN.md § Model layer.
"""
from __future__ import annotations

from torch_geometric.nn.kge import TransE as PyGTransE

from .base import ScoringModel
from .registry import register_model


@register_model("transe")
class TransE(PyGTransE, ScoringModel):
    """`__init__` exists only to translate the config-facing `embedding_dim`
    into `hidden_channels`, which is what PyG's own `TransE`/`KGEModel`
    constructor actually calls that kwarg (confirmed against
    `torch_geometric==2.8.0.post1`) — no scoring math is added or changed.
    Re-check this mapping if upgrading `torch_geometric` ever breaks it.
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        embedding_dim: int,
        p_norm: float = 1.0,
        margin: float = 1.0,
    ):
        super().__init__(
            num_nodes=num_nodes,
            num_relations=num_relations,
            hidden_channels=embedding_dim,
            p_norm=p_norm,
            margin=margin,
        )

    def score(self, head_index, rel_type, tail_index):
        return self.forward(head_index, rel_type, tail_index)
