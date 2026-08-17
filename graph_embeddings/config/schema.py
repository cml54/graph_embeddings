"""Pydantic schema for the YAML config — phase 1 ("structural") validation.

Pure: this module must never import `torch`, `torch_geometric`, or anything
under `graph_embeddings.models` — see DESIGN.md § Configuration for why the
model-name / device checks are deliberately deferred to a second,
`cli.py`-owned phase.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CorruptSide(str, Enum):
    HEAD = "head"
    TAIL = "tail"
    BOTH = "both"


class OutputFormat(str, Enum):
    PT = "pt"
    NPY = "npy"
    CSV = "csv"


class Metric(str, Enum):
    MRR = "mrr"
    HITS_1 = "hits@1"
    HITS_3 = "hits@3"
    HITS_10 = "hits@10"


class DeviceChoice(str, Enum):
    CUDA = "cuda"
    CPU = "cpu"
    AUTO = "auto"


class SplitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: float = Field(0.8, gt=0, lt=1)
    val: float = Field(0.1, gt=0, lt=1)
    test: float = Field(0.1, gt=0, lt=1)
    seed: int = 42

    @model_validator(mode="after")
    def _fractions_sum_to_one(self) -> "SplitConfig":
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"data.split fractions must sum to 1.0, got {total} "
                f"(train={self.train}, val={self.val}, test={self.test})"
            )
        return self


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path
    node_mapping_path: Path | None = None
    relation_mapping_path: Path | None = None
    split: SplitConfig = Field(default_factory=SplitConfig)


class NegativeSamplingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_negatives: int = Field(1, ge=1)
    corrupt: CorruptSide = CorruptSide.BOTH


class DataLoaderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(1024, gt=0)
    shuffle: bool = True
    num_workers: int = Field(0, ge=0)
    negative_sampling: NegativeSamplingConfig = Field(default_factory=NegativeSamplingConfig)


class ModelConfig(BaseModel):
    """`name` is only checked for *shape* (non-empty string) here; existence in
    the registry is a phase-2, `cli.py`-owned check — see DESIGN.md §
    Configuration and § Model layer.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    params: dict[str, float | int | str] = Field(default_factory=dict)


class OptimizerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["adam", "adamw", "sgd"] = "adam"
    lr: float = Field(0.01, gt=0)
    weight_decay: float = Field(0.0, ge=0)


class EarlyStoppingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patience: int = Field(10, ge=1)
    metric: str = "val_mrr"


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(100, ge=1)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig)
    device: DeviceChoice = DeviceChoice.AUTO
    seed: int = 42
    checkpoint_dir: Path = Path("./checkpoints")
    log_every: int = Field(10, ge=1)


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metrics: list[Metric] = Field(
        default_factory=lambda: [Metric.MRR, Metric.HITS_1, Metric.HITS_3, Metric.HITS_10]
    )
    filtered: bool = True
    eval_every: int = Field(5, ge=1)
    eval_batch_size: int = Field(512, gt=0)


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dir: Path = Path("./output")
    formats: list[OutputFormat] = Field(default_factory=lambda: [OutputFormat.PT])
    save_relation_embeddings: bool = True


class Config(BaseModel):
    """Top-level, validated config — see DESIGN.md § Configuration for the field
    ownership table (which module consumes which section).
    """

    model_config = ConfigDict(extra="forbid")

    data: DataConfig
    dataloader: DataLoaderConfig = Field(default_factory=DataLoaderConfig)
    model: ModelConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _early_stopping_metric_is_tracked(self) -> "Config":
        """Not explicitly called out in DESIGN.md, but in the same fail-fast
        spirit as the rest of § Configuration: `early_stopping.metric` should
        name something `evaluation.metrics` actually computes, or EarlyStopping
        would KeyError on the first eval instead of failing at config time.
        """
        metric_name = self.training.early_stopping.metric
        if not metric_name.startswith("val_"):
            raise ValueError(
                f"training.early_stopping.metric must start with 'val_', got {metric_name!r}"
            )
        bare = metric_name.removeprefix("val_")
        tracked = {m.value for m in self.evaluation.metrics}
        if bare not in tracked:
            raise ValueError(
                f"training.early_stopping.metric 'val_{bare}' isn't in "
                f"evaluation.metrics {sorted(tracked)}"
            )
        return self
