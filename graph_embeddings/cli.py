"""`graphembed train|evaluate|export --config …` — see DESIGN.md § CLI.

Deliberately the one module that imports `graph_embeddings.models` before
config's registry-dependent validation runs (phase 2) — see DESIGN.md §
Configuration and § Pipeline for why `config/loader.py` itself never does
this.
"""
from __future__ import annotations

import sys

import click

from .config import ConfigError, load_config
from .utils.logging import get_logger
from .utils.seed import seed_everything

logger = get_logger()


def _prepare(config_path: str):
    """Phase 1 (structural) + phase 2 (registry, device) validation, in order."""
    cfg = load_config(config_path)  # phase 1

    from . import models  # phase 2 bootstrap: import triggers @register_model
    from .utils.device import resolve_device

    if cfg.model.name not in models.registered_names():
        raise ConfigError(
            f"unknown model.name {cfg.model.name!r}; registered models: "
            f"{', '.join(models.registered_names())}"
        )
    device = resolve_device(cfg.training.device)
    return cfg, device


@click.group()
def main() -> None:
    """graphembed — train, evaluate, and export TransE knowledge graph embeddings."""


@main.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option(
    "--resume",
    "resume_path",
    default=None,
    type=click.Path(),
    help="Resume from a last.pt checkpoint (defaults to training.checkpoint_dir/last.pt).",
)
def train(config_path: str, resume_path: str | None) -> None:
    """Run the full pipeline (Data → Loader → Model → Trainer → Export)."""
    try:
        cfg, device = _prepare(config_path)
    except ConfigError as exc:
        logger.error(str(exc))
        sys.exit(1)

    seed_everything(cfg.training.seed)

    from .data.io import load_pyg_data
    from .data.splitting import split_triples
    from .export.exporter import export
    from .loaders.factory import build_loader
    from .models.registry import build_model
    from .training.metrics import FilterIndex
    from .training.trainer import Trainer

    graph = load_pyg_data(cfg.data.path)
    splits = split_triples(graph, cfg.data.split)

    train_loader, negative_sampler = build_loader(
        cfg.dataloader, splits.train, graph.num_nodes, seed=cfg.training.seed
    )
    model = build_model(cfg.model, graph.num_nodes, graph.num_relations)
    filter_index = FilterIndex.build(*graph.triples())

    trainer = Trainer(
        cfg=cfg,
        model=model,
        device=device,
        train_loader=train_loader,
        negative_sampler=negative_sampler,
        val_triples=splits.val,
        filter_index=filter_index,
        num_nodes=graph.num_nodes,
    )
    if resume_path is not None:
        trainer.resume(resume_path)

    result = trainer.fit()
    final_metrics = (
        {"val_mrr": result.mrr, **{f"val_hits@{k}": v for k, v in result.hits_at.items()}}
        if result
        else {}
    )
    out_dir = export(model, cfg, final_metrics)
    logger.info(f"wrote embeddings + run_metadata.json to {out_dir}")


@main.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--checkpoint", "checkpoint_path", required=True, type=click.Path(exists=True))
def evaluate(config_path: str, checkpoint_path: str) -> None:
    """Reload a checkpoint's weights and re-score against the held-out test split."""
    try:
        cfg, device = _prepare(config_path)
    except ConfigError as exc:
        logger.error(str(exc))
        sys.exit(1)

    import torch

    from .data.io import load_pyg_data
    from .data.splitting import split_triples
    from .models.registry import build_model
    from .training.metrics import FilterIndex
    from .training.metrics import evaluate as run_eval

    graph = load_pyg_data(cfg.data.path)
    splits = split_triples(graph, cfg.data.split)
    model = build_model(cfg.model, graph.num_nodes, graph.num_relations)
    model.load_state_dict(torch.load(checkpoint_path, weights_only=False))
    model.to(device).eval()

    filter_index = FilterIndex.build(*graph.triples())
    result = run_eval(
        model,
        splits.test,
        filter_index,
        graph.num_nodes,
        filtered=cfg.evaluation.filtered,
        eval_batch_size=cfg.evaluation.eval_batch_size,
    )
    hits = " ".join(f"hits@{k}={v:.4f}" for k, v in result.hits_at.items())
    logger.info(f"test MRR={result.mrr:.4f} {hits}")


@main.command(name="export")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--checkpoint", "checkpoint_path", required=True, type=click.Path(exists=True))
def export_cmd(config_path: str, checkpoint_path: str) -> None:
    """Reload a checkpoint's weights and export embeddings without retraining."""
    try:
        cfg, device = _prepare(config_path)
    except ConfigError as exc:
        logger.error(str(exc))
        sys.exit(1)

    import torch

    from .data.io import load_pyg_data
    from .export.exporter import export as export_run
    from .models.registry import build_model

    graph = load_pyg_data(cfg.data.path)
    model = build_model(cfg.model, graph.num_nodes, graph.num_relations)
    model.load_state_dict(torch.load(checkpoint_path, weights_only=False))
    model.to(device).eval()

    out_dir = export_run(model, cfg)
    logger.info(f"wrote embeddings + run_metadata.json to {out_dir}")


if __name__ == "__main__":
    main()
