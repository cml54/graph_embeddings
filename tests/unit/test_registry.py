"""Registry lookup errors — see DESIGN.md § Testing strategy."""
import pytest

from graph_embeddings.config import ConfigError
from graph_embeddings.models.registry import build_model, register_model


class _FakeModelConfig:
    name = "does-not-exist"
    params = {}


def test_unregistered_model_raises_config_error():
    with pytest.raises(ConfigError, match="unknown model.name"):
        build_model(_FakeModelConfig(), num_nodes=1, num_relations=1)


def test_register_model_requires_scoring_model_subclass():
    with pytest.raises(TypeError):

        @register_model("not-a-scoring-model")
        class NotAModel:
            pass
