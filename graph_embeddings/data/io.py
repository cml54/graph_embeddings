"""load_pyg_data(): Data/HeteroData on disk -> homogeneous graph + triples. See
DESIGN.md § Data layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch_geometric.data import Data, HeteroData

from ..config.errors import ConfigError

_SPLIT_MASKS = ("train_mask", "val_mask", "test_mask")


@dataclass
class LoadedGraph:
    """Homogeneous view of the input graph — what every downstream stage
    consumes.
    """

    edge_index: Tensor  # [2, E]
    edge_type: Tensor  # [E], int64
    num_nodes: int
    num_relations: int
    train_mask: Tensor | None = None
    val_mask: Tensor | None = None
    test_mask: Tensor | None = None

    @property
    def has_masks(self) -> bool:
        return self.train_mask is not None

    def triples(self) -> tuple[Tensor, Tensor, Tensor]:
        head_index, tail_index = self.edge_index
        return head_index, self.edge_type, tail_index


def load_pyg_data(path: str | Path) -> LoadedGraph:
    """Load a `torch.save`d PyG `Data` or `HeteroData` object and coerce it to
    the homogeneous form every other stage consumes.

    Raises `ConfigError` (naming the missing field, not a generic stack trace)
    if `edge_type` is absent, or if a split mask is present on some edge types
    but not others.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"data.path not found: {path}")

    obj = torch.load(path, weights_only=False)

    if isinstance(obj, HeteroData):
        data = _coerce_hetero(obj)
    elif isinstance(obj, Data):
        data = obj
    else:
        raise ConfigError(
            f"{path} must contain a torch_geometric Data or HeteroData object, "
            f"got {type(obj).__name__}"
        )

    if getattr(data, "edge_type", None) is None:
        raise ConfigError(
            f"{path}: missing required field 'edge_type' — TransE scores "
            f"relations, not just adjacency (see DESIGN.md § Data layer)"
        )

    num_nodes = (
        int(data.num_nodes)
        if getattr(data, "num_nodes", None) is not None
        else int(data.edge_index.max()) + 1
    )
    num_relations = (
        int(data.num_relations)
        if getattr(data, "num_relations", None) is not None
        else int(data.edge_type.max()) + 1
    )

    masks = {name: getattr(data, name, None) for name in _SPLIT_MASKS}
    present = {name: m for name, m in masks.items() if m is not None}
    if present and len(present) != len(_SPLIT_MASKS):
        missing = sorted(set(_SPLIT_MASKS) - set(present))
        raise ConfigError(
            f"{path}: split mask(s) {sorted(present)} present but {missing} "
            f"missing — provide all three (train_mask/val_mask/test_mask) or none"
        )

    return LoadedGraph(
        edge_index=data.edge_index,
        edge_type=data.edge_type,
        num_nodes=num_nodes,
        num_relations=num_relations,
        train_mask=masks["train_mask"],
        val_mask=masks["val_mask"],
        test_mask=masks["test_mask"],
    )


def _coerce_hetero(hetero: HeteroData) -> Data:
    """`HeteroData` -> homogeneous `Data`, naming exactly which per-type
    attributes get merged rather than relying on `to_homogeneous()`'s defaults
    for anything split-relevant — see DESIGN.md § Data layer for why (silent
    mask dummy-fill via `dummy_values=True`).
    """
    edge_attrs = [name for name in _SPLIT_MASKS if _present_on_any_edge_type(hetero, name)]

    for name in edge_attrs:
        missing_types = [et for et in hetero.edge_types if name not in hetero[et]]
        if missing_types:
            raise ConfigError(
                f"HeteroData: '{name}' present on some edge types but missing "
                f"from {missing_types} — provide it on every edge type or none"
            )

    # add_edge_type=True merges per-type edges into the single `edge_type`
    # vocabulary every other stage expects.
    return hetero.to_homogeneous(edge_attrs=edge_attrs or None, add_edge_type=True)


def _present_on_any_edge_type(hetero: HeteroData, attr: str) -> bool:
    return any(attr in hetero[et] for et in hetero.edge_types)
