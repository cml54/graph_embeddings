"""Plain `{name -> class}` registry populated by `@register_model` as an import
side effect. See DESIGN.md § Model layer for why `config/loader.py` never
imports this module directly — `cli.py` does, as an explicit phase-2 bootstrap
step (see DESIGN.md § Configuration).
"""
from __future__ import annotations

from ..config.errors import ConfigError
from ..config.schema import ModelConfig
from .base import ScoringModel

_REGISTRY: dict[str, type[ScoringModel]] = {}


def register_model(name: str):
    """Class decorator: register `cls` under `name`, enforcing the
    `ScoringModel` contract at registration time so a model missing `score()`
    fails on import rather than as an `AttributeError` deep in the trainer or
    `training/metrics.py` later.
    """

    def _decorator(cls: type[ScoringModel]) -> type[ScoringModel]:
        if not (isinstance(cls, type) and issubclass(cls, ScoringModel)):
            raise TypeError(
                f"@register_model({name!r}): {cls.__name__} must subclass "
                f"ScoringModel and implement score()"
            )
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ConfigError(
                f"model name {name!r} is already registered to "
                f"{_REGISTRY[name].__name__}, cannot re-register to {cls.__name__}"
            )
        _REGISTRY[name] = cls
        return cls

    return _decorator


def build_model(model_cfg: ModelConfig, num_nodes: int, num_relations: int) -> ScoringModel:
    """Look up `model_cfg.name` in the registry and instantiate it.

    Raises `ConfigError` listing the registered names if `model_cfg.name`
    isn't registered — never a silent fallback. Requires
    `graph_embeddings.models` to have been imported first (registration is an
    import side effect); `cli.py` guarantees that ordering, see DESIGN.md §
    Configuration.
    """
    cls = _REGISTRY.get(model_cfg.name)
    if cls is None:
        known = ", ".join(sorted(_REGISTRY)) or "(none registered — did cli.py import graph_embeddings.models?)"
        raise ConfigError(f"unknown model.name {model_cfg.name!r}; registered models: {known}")
    return cls(num_nodes=num_nodes, num_relations=num_relations, **model_cfg.params)


def registered_names() -> list[str]:
    return sorted(_REGISTRY)
