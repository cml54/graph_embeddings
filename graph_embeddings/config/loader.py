"""YAML → validated Config. Phase 1 ("structural") validation only — see
DESIGN.md § Configuration. This module must not import `torch`,
`torch_geometric`, or `graph_embeddings.models`; the model-registry and device
checks are phase 2, owned by `cli.py`.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from .errors import ConfigError
from .schema import Config


def load_config(path: str | Path) -> Config:
    """Read a YAML file and validate it into a `Config`.

    Raises `ConfigError` with a specific, human-readable message (not a raw
    pydantic traceback) on any structural problem: missing required field,
    wrong type, an unknown key, split fractions that don't sum to 1, etc.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")

    with path.open("r") as f:
        try:
            raw = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path} is not valid YAML: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must parse to a YAML mapping at the top level")

    try:
        return Config.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(path, exc)) from exc


def _format_validation_error(path: Path, exc: ValidationError) -> str:
    lines = [f"invalid config {path}:"]
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        lines.append(f"  - {loc}: {err['msg']}")
    return "\n".join(lines)
