"""EarlyStopping, Checkpoint, Logging — separate objects the trainer calls at
fixed points, per DESIGN.md § Training.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


class EarlyStopping:
    """Watches a chosen metric, signals stop after `patience` epochs without
    improvement (higher is better — matches MRR/Hits@k).
    """

    def __init__(self, patience: int, metric: str):
        self.patience = patience
        self.metric = metric
        self.best: float | None = None
        self.num_bad_epochs = 0

    def step(self, metrics: dict[str, float]) -> bool:
        """Returns True if training should stop."""
        value = metrics[self.metric]
        if self.best is None or value > self.best:
            self.best = value
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        return self.num_bad_epochs >= self.patience

    def state_dict(self) -> dict[str, Any]:
        return {"best": self.best, "num_bad_epochs": self.num_bad_epochs}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best = state["best"]
        self.num_bad_epochs = state["num_bad_epochs"]


class Checkpoint:
    """Writes `best.pt` (lightweight model-only state, for `evaluate`/`export`)
    and `last.pt` (full training state, for `--resume`) every epoch. See
    DESIGN.md § Training, "Resuming".
    """

    def __init__(self, checkpoint_dir: str | Path):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._best_value: float | None = None

    def maybe_save_best(self, model, metric_value: float) -> None:
        if self._best_value is None or metric_value > self._best_value:
            self._best_value = metric_value
            torch.save(model.state_dict(), self.checkpoint_dir / "best.pt")

    def save_last(self, model, optimizer, epoch: int, early_stopping: EarlyStopping) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "early_stopping": early_stopping.state_dict(),
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "torch_cuda": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None,
                },
            },
            self.checkpoint_dir / "last.pt",
        )

    def load_last(self, path: str | Path | None = None) -> dict[str, Any]:
        path = Path(path) if path else self.checkpoint_dir / "last.pt"
        return torch.load(path, weights_only=False)


class Logging:
    """Per-epoch loss/metrics to stdout and a CSV file. Deliberately narrow so
    a different sink (e.g. a W&B callback) can be swapped in without touching
    `Trainer.fit()`'s loop — see DESIGN.md § Training.
    """

    def __init__(self, csv_path: str | Path | None = None):
        self.csv_path = Path(csv_path) if csv_path else None
        self._csv_header_written = False

    def log(self, epoch: int, row: dict[str, float]) -> None:
        print(f"epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" for k, v in row.items()))
        if self.csv_path is None:
            return
        mode = "a" if self._csv_header_written else "w"
        with self.csv_path.open(mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", *row.keys()])
            if not self._csv_header_written:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow({"epoch": epoch, **row})
