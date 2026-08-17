"""Writes embeddings + id maps + run metadata. See DESIGN.md § Export."""
from __future__ import annotations

import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ..config.schema import Config, OutputFormat
from ..models.base import ScoringModel


def _load_id_map(path) -> list | dict | None:
    if path is None:
        return None
    with open(path) as f:
        return json.load(f)


def _write_tensor(tensor: torch.Tensor, base_path: Path, formats: list[OutputFormat]) -> None:
    array = tensor.detach().cpu().numpy()
    if OutputFormat.PT in formats:
        torch.save(tensor.detach().cpu(), base_path.with_suffix(".pt"))
    if OutputFormat.NPY in formats:
        np.save(base_path.with_suffix(".npy"), array)
    if OutputFormat.CSV in formats:
        with base_path.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.writer(f)
            for row in array:
                writer.writerow(row.tolist())


def export(
    model: ScoringModel,
    cfg: Config,
    final_metrics: dict[str, float] | None = None,
) -> Path:
    """Write entity/relation embeddings, id_map.json, and run_metadata.json to
    `cfg.output.dir`, in every format listed in `cfg.output.formats`.
    """
    out_dir = Path(cfg.output.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # PyG's KGEModel base class names these `node_emb` / `rel_emb`; verify
    # against the installed torch_geometric version if this errors.
    entity_embeddings = getattr(model, "node_emb", None)
    if entity_embeddings is not None:
        _write_tensor(entity_embeddings.weight, out_dir / "entity_embeddings", cfg.output.formats)

    if cfg.output.save_relation_embeddings:
        relation_embeddings = getattr(model, "rel_emb", None)
        if relation_embeddings is not None:
            _write_tensor(
                relation_embeddings.weight, out_dir / "relation_embeddings", cfg.output.formats
            )

    id_map = {
        "nodes": _load_id_map(cfg.data.node_mapping_path),
        "relations": _load_id_map(cfg.data.relation_mapping_path),
    }
    with (out_dir / "id_map.json").open("w") as f:
        json.dump(id_map, f, indent=2)

    metadata = {
        "config": cfg.model_dump(mode="json"),
        "final_metrics": final_metrics or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
    }
    with (out_dir / "run_metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2, default=str)

    return out_dir
