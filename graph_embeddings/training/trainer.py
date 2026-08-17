"""Trainer.fit(): the epoch loop — see DESIGN.md § Training. DDP itself
(init_process_group / DistributedDataParallel wrapping, rank-0-only eval, the
early-stop broadcast) is designed but not implemented in v1 — see DESIGN.md §
Multi-GPU training; `_world_size` below is the one hook left in place for that
seam.
"""
from __future__ import annotations

import os

import torch
from torch import optim

from ..config.schema import Config, OptimizerConfig
from ..loaders.factory import NegativeSampler
from ..models.base import ScoringModel
from .callbacks import Checkpoint, EarlyStopping, Logging
from .metrics import EvalResult, FilterIndex, evaluate


def _make_optimizer(model: ScoringModel, cfg: OptimizerConfig) -> optim.Optimizer:
    params = model.parameters()
    if cfg.name == "adam":
        return optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.name == "adamw":
        return optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.name == "sgd":
        return optim.SGD(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer {cfg.name!r}")  # unreachable: schema Literal enforces this


def _restore_rng_state(state: dict) -> None:
    import random

    import numpy as np

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


class Trainer:
    """Owns the epoch loop: pull a batch and its negatives, compute margin
    ranking loss over `model.score()`, step the optimizer, evaluate on cadence
    (plus always once more at the final epoch — see DESIGN.md § Training).
    """

    def __init__(
        self,
        cfg: Config,
        model: ScoringModel,
        device: torch.device,
        train_loader,
        negative_sampler: NegativeSampler,
        val_triples: tuple,
        filter_index: FilterIndex,
        num_nodes: int,
    ):
        self.cfg = cfg
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.negative_sampler = negative_sampler
        self.val_triples = val_triples
        self.filter_index = filter_index
        self.num_nodes = num_nodes

        self.optimizer = _make_optimizer(model, cfg.training.optimizer)
        self.early_stopping = EarlyStopping(
            patience=cfg.training.early_stopping.patience,
            metric=cfg.training.early_stopping.metric,
        )
        self.checkpoint = Checkpoint(cfg.training.checkpoint_dir)
        self.logging = Logging(csv_path=cfg.training.checkpoint_dir / "metrics.csv")
        self.margin = float(cfg.model.params.get("margin", 1.0))

        self._start_epoch = 1
        self._world_size = int(os.environ.get("WORLD_SIZE", "1"))

    def resume(self, path: str | None = None) -> None:
        """Restore model, optimizer, epoch counter, EarlyStopping counters,
        and RNG state from `last.pt` — see DESIGN.md § Training, "Resuming".
        Best-effort continuation, not a bit-identical replay (see design doc).
        """
        state = self.checkpoint.load_last(path)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.early_stopping.load_state_dict(state["early_stopping"])
        self._start_epoch = state["epoch"] + 1
        _restore_rng_state(state["rng_state"])

    def _step(self, head, rel, tail) -> torch.Tensor:
        head, rel, tail = head.to(self.device), rel.to(self.device), tail.to(self.device)
        neg_head, neg_rel, neg_tail = self.negative_sampler.sample(head, rel, tail)

        pos_score = self.model.score(head, rel, tail)
        neg_score = self.model.score(neg_head, neg_rel, neg_tail)

        num_negatives = neg_score.numel() // pos_score.numel()
        loss = torch.relu(
            self.margin + pos_score.repeat_interleave(num_negatives) - neg_score
        ).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.detach()

    def _evaluate_val(self) -> EvalResult:
        self.model.eval()
        result = evaluate(
            self.model,
            self.val_triples,
            self.filter_index,
            self.num_nodes,
            filtered=self.cfg.evaluation.filtered,
            eval_batch_size=self.cfg.evaluation.eval_batch_size,
        )
        self.model.train()
        return result

    def fit(self) -> EvalResult | None:
        epochs = self.cfg.training.epochs
        eval_every = self.cfg.evaluation.eval_every
        last_result: EvalResult | None = None

        for epoch in range(self._start_epoch, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            for head, rel, tail in self.train_loader:
                epoch_loss += self._step(head, rel, tail).item()

            is_cadence_hit = epoch % eval_every == 0
            is_final = epoch == epochs
            should_stop = False

            if is_cadence_hit or is_final:
                last_result = self._evaluate_val()
                metrics = {
                    "val_mrr": last_result.mrr,
                    **{f"val_hits@{k}": v for k, v in last_result.hits_at.items()},
                }
                self.logging.log(epoch, {"loss": epoch_loss, **metrics})
                self.checkpoint.maybe_save_best(self.model, metrics[self.early_stopping.metric])
                should_stop = self.early_stopping.step(metrics)

            self.checkpoint.save_last(self.model, self.optimizer, epoch, self.early_stopping)

            if should_stop:
                break

        return last_result
