"""Minimal stdlib logger setup — the CLI's own progress/error messages,
distinct from `training/callbacks.py::Logging` (per-epoch metrics).
"""
from __future__ import annotations

import logging
import sys


def get_logger(name: str = "graphembed") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
