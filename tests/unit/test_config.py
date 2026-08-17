"""Structural config validation edge cases — see DESIGN.md § Testing strategy."""
import pytest

from graph_embeddings.config import ConfigError, load_config


def test_split_fractions_must_sum_to_one(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
data:
  path: ./data.pt
  split: {train: 0.8, val: 0.1, test: 0.2}
model: {name: transe}
"""
    )
    with pytest.raises(ConfigError):
        load_config(bad)


def test_unknown_top_level_key_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
data: {path: ./data.pt}
model: {name: transe}
not_a_real_section: {}
"""
    )
    with pytest.raises(ConfigError):
        load_config(bad)


def test_early_stopping_metric_must_be_tracked(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
data: {path: ./data.pt}
model: {name: transe}
training:
  early_stopping: {metric: val_hits@1}
evaluation:
  metrics: [mrr]
"""
    )
    with pytest.raises(ConfigError):
        load_config(bad)


def test_minimal_config_loads_with_defaults(tmp_path):
    ok = tmp_path / "ok.yaml"
    ok.write_text(
        """
data:
  path: ./data.pt
model:
  name: transe
  params: {embedding_dim: 8}
"""
    )
    cfg = load_config(ok)
    assert cfg.model.name == "transe"
    assert cfg.dataloader.negative_sampling.corrupt.value == "both"
    assert cfg.training.device.value == "auto"
