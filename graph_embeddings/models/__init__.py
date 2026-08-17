"""Importing this package populates the model registry as a side effect — see
DESIGN.md § Configuration for why `cli.py`, not `config/loader.py`, is the
module that triggers this import.
"""
from . import transe  # noqa: F401  (import triggers @register_model)
from .base import ScoringModel
from .registry import build_model, register_model, registered_names

__all__ = ["ScoringModel", "build_model", "register_model", "registered_names"]
