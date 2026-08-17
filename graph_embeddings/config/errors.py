"""Shared config-related exceptions.

`ConfigError` is the one exception type raised for every "the input doesn't
match what the framework needs" case named across DESIGN.md — a missing
`edge_type`, an unknown `model.name`, inconsistent split masks across
`HeteroData` edge types, an unavailable `cuda` device, and so on. Callers
should never need to catch a bare `ValueError`/`KeyError` to handle a
user-facing config problem.
"""


class ConfigError(Exception):
    """Raised for any user-facing configuration or input-data problem.

    Always raised with a specific, actionable message naming the offending
    field or file — never a generic stack trace. See DESIGN.md § Data layer
    and § Configuration for the fail-fast philosophy this exists to serve.
    """
