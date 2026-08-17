# graph-embeddings

YAML-driven knowledge graph embedding framework built on PyTorch Geometric. v1
trains TransE; a second scoring function (DistMult, ComplEx, RotatE, …) is a
registration, not a rewrite. Full design rationale: [DESIGN.md](DESIGN.md).

## Status

Scaffolding, implemented and smoke-tested end-to-end (`torch==2.13.0+cpu`,
`torch_geometric==2.8.0.post1`, in a throwaway venv — not committed here):
`pytest` (10/10 unit tests), `graphembed train`/`evaluate`/`export`/
`train --resume` against the synthetic toy graph on CPU, and the `HeteroData`
coercion + mask-consistency check (both the happy path and the
`ConfigError`-on-inconsistent-masks path) against a hand-built `HeteroData`
object. Not yet exercised:

- real benchmark data (AIFB/WN18RR/FB15k-237) or a GPU — only the synthetic
  toy graph on CPU has actually been trained
- multi-GPU/DDP — deliberately not implemented, see DESIGN.md § Multi-GPU
  training
- `tests/fixtures/hetero_toy.pt`, the committed `HeteroData` binary fixture
  DESIGN.md's test tier 2 expects, doesn't exist yet — the coercion logic
  itself was verified against an equivalent object built inline instead
- the Integration/Regression/Benchmark test tiers from DESIGN.md § Testing
  strategy — only the Unit tier has tests written so far

## Install

    pip install -e ".[dev]"

## Quickstart

    graphembed train --config examples/configs/transe_fb15k237.yaml

## Layout

See DESIGN.md § Repository layout for the full module map and what owns what;
the on-disk layout here matches it exactly.
