# TransE Embedding Framework — Design

Architecture design for a YAML-driven knowledge graph embedding framework built on PyTorch
Geometric (PyG). v1 supports one model, TransE; every other layer is written so a second
scoring function is a registration, not a rewrite.

## Scope

**In scope**

- Train TransE from a PyG graph via a single YAML config — no code changes to run a job
- Entity and relation embeddings, exported with id mappings back to the source graph
- Standard KGE evaluation: filtered MRR, Hits@1/3/10 on a held-out edge split
- A model registry so a second scoring function (DistMult, ComplEx, RotatE) is additive

**Out of scope, v1**

- GNN encoders (R-GCN, CompGCN) — noted as a Phase 2 seam, not built now
- Multi-GPU training — designed below (see [Multi-GPU training](#multi-gpu-training)), not
  implemented until the single-GPU path is in place
- Multi-node distributed training, hyperparameter search
- An inference/serving API — the output is a static artifact, not a lookup service
- Building the input PyG file — converting from Neo4j, RDF, etc. happens upstream

## Pipeline

Every run is the same six stages in the same order, each owned by one module:

```
Config → Data → Loader → Model → Trainer → Export
  01       02      03       04       05        06
```

1. **Config** — YAML → validated `Config`
2. **Data** — load graph, split triples
3. **Loader** — batch + negative sample
4. **Model** — build from registry
5. **Trainer** — fit, checkpoint, evaluate
6. **Export** — embeddings + metadata

The `config` module is the only one every other module imports from; no module reaches into
another's internals. That's what keeps a new model, a new negative-sampling strategy, or a
new export format a local change. (One deliberate exception, not a violation: `cli.py` — the
entrypoint, which already depends on everything — sequences imports so the model registry is
populated before config's registry-dependent check runs; `config` itself never imports
`models`. See [Configuration](#configuration).)

## Repository layout

```
graph_embeddings/
  cli.py                    # `graphembed train|evaluate|export --config …`
  config/
    schema.py                # pydantic models: DataConfig, ModelConfig, …
    loader.py                 # YAML → Config, with fail-fast validation
  data/
    io.py                      # load_pyg_data(): Data/HeteroData → triples
    splitting.py                # train/val/test edge split
  loaders/
    factory.py                   # DataLoaderConfig → torch DataLoader
  models/
    base.py                       # ScoringModel interface (adapts PyG's own KGEModel)
    transe.py                      # registers PyG's torch_geometric.nn.kge.TransE
    registry.py                     # @register_model("transe") → factory lookup
  training/
    trainer.py                       # epoch loop, eval cadence, device mgmt
    callbacks.py                      # EarlyStopping, Checkpoint, Logging
    metrics.py                         # filtered MRR, Hits@k
  export/
    exporter.py                         # writes embeddings + id maps + run metadata
  utils/
    seed.py, logging.py
tests/
  fixtures/
    synthetic.py               # generates the toy KG fixture, no download
    hetero_toy.pt               # hand-authored HeteroData fixture, committed
examples/
  configs/transe_fb15k237.yaml
pyproject.toml
```

## Configuration

The config file is the only interface a user touches. Validation runs in two phases, both
completing before any data is loaded or any GPU is touched:

1. **Structural** (`config/loader.py`, pydantic) — field types, required fields, split
   fractions summing to 1, enum values like `negative_sampling.corrupt` — pure, no `torch` or
   `torch_geometric` import required, so a bad field name or an out-of-range value fails in
   milliseconds.
2. **Registry** (`cli.py`, immediately after phase 1) — `model.name` is checked against the
   model registry. This can't run inside phase 1: the registry is only populated by *importing*
   each `models/*.py` file (see [Model layer](#model-layer)), and `config/loader.py` deliberately
   never imports `models` — doing so would mean config reaching into another module's internals,
   which the [pipeline boundary](#pipeline) rules out. Instead `cli.py` imports
   `graphembed.models` (triggering registration) right after phase 1 and before the Data stage
   begins, so an unknown `model.name` still fails at startup — a phase later than a typo'd field
   name, but still before any dataset is loaded or GPU touched.

`training.device` is resolved in phase 2 as well, since checking it needs `torch` already
imported for the registry check. It accepts `cuda`, `cpu`, or `auto`: `auto` picks `cuda` if
`torch.cuda.is_available()`, else falls back to `cpu`; `cuda` requested explicitly but
unavailable fails immediately with a clear error rather than surfacing as a CUDA error deep
inside `Trainer`. Either way the *resolved* device — not just the requested one — is recorded
in `run_metadata.json` at export time.

```yaml
# transe_fb15k237.yaml
data:
  path: ./data/fb15k237.pt        # torch.save'd PyG Data / HeteroData
  node_mapping_path: ./data/entity_ids.json    # optional, for export
  relation_mapping_path: ./data/relation_ids.json
  split:
    train: 0.8
    val: 0.1
    test: 0.1
    seed: 42

dataloader:
  batch_size: 1024
  shuffle: true
  num_workers: 4
  negative_sampling:
    num_negatives: 1
    corrupt: both              # head | tail | both

model:
  name: transe
  params:
    embedding_dim: 128
    p_norm: 1
    margin: 1.0

training:
  epochs: 100
  optimizer: {name: adam, lr: 0.01, weight_decay: 0.0}
  early_stopping: {patience: 10, metric: val_mrr}
  device: cuda                 # cuda | cpu | auto — see Configuration
  seed: 42
  checkpoint_dir: ./checkpoints
  log_every: 10

evaluation:
  metrics: [mrr, hits@1, hits@3, hits@10]
  filtered: true             # standard filtered protocol; false = raw ranking
  eval_every: 5
  eval_batch_size: 512       # candidate entities scored per forward pass during ranking

output:
  dir: ./output
  formats: [pt, csv]
  save_relation_embeddings: true
```

| Section | Owns | Consumed by |
|---|---|---|
| `data` | where the graph lives, how it's split | `data/io.py`, `data/splitting.py` |
| `dataloader` | batching and negative sampling | `loaders/factory.py` |
| `model` | which scoring function, its hyperparameters | `models/registry.py` |
| `training` | optimizer, schedule, stopping, device | `training/trainer.py` |
| `evaluation` | which metrics, how often | `training/metrics.py` |
| `output` | where and in what format embeddings land | `export/exporter.py` |

## Data layer

The input is a single `torch.save`d PyG `Data` (or `HeteroData`, coerced to homogeneous form)
containing, at minimum:

| Field | Shape | Required |
|---|---|---|
| `edge_index` | `[2, E]` | yes |
| `edge_type` | `[E]`, int64 relation ids | yes — TransE scores relations, not just adjacency |
| `num_nodes` | scalar | inferred from `edge_index` if absent |
| `num_relations` | scalar | inferred as `edge_type.max() + 1` if absent |
| `train_mask` / `val_mask` / `test_mask` | `[E]`, bool | optional — used instead of a random split when present |

`data/io.py::load_pyg_data()` loads the object, checks for `edge_type`, and raises a specific
`ConfigError` (naming the missing field, not a generic stack trace) rather than silently
collapsing the graph to a single relation. It emits `(head_index, rel_type, tail_index)`
triples — the shape both training and evaluation consume.

For `HeteroData` input, `load_pyg_data()` calls `HeteroData.to_homogeneous(edge_attrs=[...])`,
naming exactly which per-type attributes get merged — relation-defining fields into the single
`edge_type` vocabulary, and `train_mask`/`val_mask`/`test_mask` when present — rather than
relying on `to_homogeneous()`'s defaults for anything split-relevant. Left to its defaults,
`to_homogeneous()`'s `dummy_values=True` would silently fill a mask missing from one edge type
with `False`, which means that edge type is silently excluded from every split rather than
erroring. To avoid that, `load_pyg_data()` validates mask presence after coercion: if a split
mask exists on any edge type it must exist on all of them, or it raises a `ConfigError` naming
the edge type it's missing from — the same fail-loud idiom used for a missing `edge_type` above.

`data/splitting.py` applies `data.split` at the edge level with the given seed when no mask
fields are present; when they are, the file's own split is treated as authoritative and the
config's `split` block is ignored.

> Optional `node_mapping_path` / `relation_mapping_path` — a JSON array or object mapping PyG
> integer index → original id/name — are only read at export time, to make the output
> embeddings joinable back to source entities. Training never touches them.

## DataLoader & negative sampling

PyG's `torch_geometric.nn.kge.KGEModel.loader()` only batches *positive* triples — it does no
corruption itself; that lives in each model's `loss()`, which calls PyG's own `random_sample()`
and is hardcoded to exactly one negative per positive via a batch-level 50/50 head/tail split.
Neither is configurable, so `dataloader.negative_sampling` isn't reachable by wrapping either —
`loaders/factory.py` owns real negative-sampling logic instead. `build_loader(cfg.dataloader,
triples, num_nodes)` wraps PyG's positive-triple batching and attaches a `NegativeSampler` that
runs per batch.

**Algorithm** — for a batch of `B` positive triples, `NegativeSampler.sample(h, r, t)` produces
`num_negatives × B` corrupted triples, vectorized (no per-triple Python loop):

1. Repeat each positive triple `num_negatives` times → `(h, r, t)` tensors of length
   `num_negatives × B`.
2. Draw `num_negatives × B` random entity ids uniformly from `[0, num_nodes)`.
3. Decide which side each corrupted triple replaces:
   - `corrupt: head` — every negative replaces `h`
   - `corrupt: tail` — every negative replaces `t`
   - `corrupt: both` — an independent coin flip per negative (50/50), the standard TransE
     protocol (Bordes et al., 2013) — not a per-batch split, so `num_negatives > 1` gives a mix
     of head- and tail-corrupted negatives even for the same positive triple
4. Overwrite the chosen side with the random id, leaving the relation untouched.

Negatives are **not** checked against the true-triple set — a corrupted triple that happens to
coincide with another real edge is accepted as a rare, standard-practice false negative rather
than filtered out. That's a deliberate difference from evaluation, where excluding true triples
from the *ranking* is exactly the point (see [Evaluation](#evaluation)) — training-time negative
sampling and eval-time filtering solve different problems and are implemented separately.

`NegativeSampler`'s RNG is seeded from `training.seed` (`+ rank` under DDP, see
[Multi-GPU training](#multi-gpu-training)); with `num_workers > 0`, each DataLoader worker gets
its own generator via a seed-derived `worker_init_fn` rather than inheriting the main process's
state, so sampled negatives stay reproducible across worker counts.

Because negative count and shape are no longer the one fixed 50/50 negative PyG's `loss()`
assumes, the trainer doesn't delegate to it — see [Model layer](#model-layer) and
[Training](#training) for how `score()` and margin ranking loss replace it.

| Field | Default | Meaning |
|---|---|---|
| `batch_size` | 1024 | positive triples per step |
| `shuffle` | true | reshuffle triples each epoch |
| `num_workers` | 0 | PyTorch DataLoader worker processes |
| `negative_sampling.num_negatives` | 1 | corrupted triples generated **per positive**, vectorized in `NegativeSampler` (not PyG's `random_sample()`) |
| `negative_sampling.corrupt` | `both` | `head` / `tail` — every negative corrupts that side; `both` — each negative independently corrupts head or tail (50/50) |

## Model layer

`models/base.py` defines `ScoringModel` — deliberately not named `KGEModel`, to avoid colliding
with PyG's own `torch_geometric.nn.kge.base.KGEModel`, which the framework also imports directly
in the same files (`models/transe.py` uses both). `ScoringModel` is a small `ABC` with one
abstract method:

```python
# models/base.py
class ScoringModel(ABC):
    """Contract every @register_model class must satisfy."""
    @abstractmethod
    def score(self, head_index: Tensor, rel_type: Tensor, tail_index: Tensor) -> Tensor: ...
```

The framework doesn't reimplement TransE's distance function; `models/transe.py` registers
PyG's existing `TransE` class under the name the config uses, and satisfies `ScoringModel` by
routing `score()` to PyG's own `forward()` — no new math, just the contract:

```python
# models/transe.py
from torch_geometric.nn.kge import TransE as PyGTransE
from .base import ScoringModel
from .registry import register_model

@register_model("transe")
class TransE(PyGTransE, ScoringModel):
    def score(self, head_index, rel_type, tail_index):
        return self.forward(head_index, rel_type, tail_index)
```

This is why `ScoringModel` exists at all rather than being purely aspirational documentation:
`registry.py`'s `@register_model` decorator asserts `issubclass(cls, ScoringModel)` at
registration time, so a new model that forgets `score()` fails immediately on import — same
"never a silent fallback" spirit as the rest of the registry — rather than surfacing later as an
`AttributeError` deep in the trainer or `training/metrics.py`'s ranking code, both of which call
`score()` directly rather than PyG's higher-level `loss()`/`test()` (see
[DataLoader & negative sampling](#dataloader--negative-sampling) and
[Evaluation](#evaluation) for why those aren't reused as-is).

| `model.name` | Backing class | `params` |
|---|---|---|
| `transe` | `torch_geometric.nn.kge.TransE` | `embedding_dim`, `p_norm`, `margin` |

`models/registry.py` holds a plain `{name → class}` dict populated by the `@register_model`
decorator as an import side effect; `models/__init__.py` imports every model submodule
(`transe.py`, and each new one added per [Extending it](#extending-it)) so the registry is
fully populated the moment `graphembed.models` is imported — which `cli.py` does before the
registry validation phase runs (see [Configuration](#configuration)). `build_model(cfg.model,
num_nodes, num_relations)` then looks the name up and instantiates it with `params` unpacked as
kwargs. An unknown `model.name` fails validation there, listing the registered names — never a
silent fallback.

## Training

`training/trainer.py::Trainer.fit()` owns the epoch loop: pull a batch and its generated
negatives from the loader, compute margin ranking loss over `model.score()` on both (see
[DataLoader & negative sampling](#dataloader--negative-sampling)), step the optimizer, and —
every `evaluation.eval_every` epochs — run `metrics.evaluate()` on the validation split, and
always once more after the final epoch (including an early stop) even if that epoch isn't a
multiple of `eval_every` — so `run_metadata.json`'s final metrics are never left stale from an
earlier cadence hit, and a short run (e.g. CI's 2-epoch integration configs) still gets at least
one evaluation regardless of the configured cadence. Callbacks are separate objects the trainer
calls at fixed points, so stopping logic doesn't live inside the loop:

- **EarlyStopping** — watches `training.early_stopping.metric` (e.g. `val_mrr`), stops after
  `patience` epochs without improvement
- **Checkpoint** — writes two files to `training.checkpoint_dir` every epoch: `best.pt`, the
  lightweight best-so-far model state dict alone (what `evaluate`/`export` load), and `last.pt`,
  the full training state needed to resume an interrupted run — model weights, optimizer state,
  the epoch counter, EarlyStopping's patience counter and best-metric-so-far, and RNG state
  (Python/NumPy/Torch CPU+CUDA). `last.pt` is overwritten every epoch regardless of improvement,
  so a crash loses at most one epoch of progress
- **Logging** — per-epoch loss and metrics to stdout/CSV; pluggable sink (e.g. a W&B callback)
  without touching the loop

`utils/seed.py::seed_everything(training.seed)` is called once at startup, seeding Python,
NumPy, and Torch (CPU and CUDA) — a run is reproducible from the config alone, and (see below)
resuming from `last.pt` restores that RNG state rather than reseeding fresh.

**Resuming** — `graphembed train --config … --resume [path]` (defaults to
`training.checkpoint_dir/last.pt` when `--resume` is passed with no path) restores `last.pt`'s
full state before the epoch loop starts: model weights, optimizer state, the epoch counter (so
the loop continues at epoch *N+1*, not epoch 0), and EarlyStopping's counters (so a resume
doesn't spuriously reset patience or re-treat the restored epoch as a fresh improvement). RNG
state is restored too, but resume is a **best-effort continuation**, not a bit-identical replay
of what an uninterrupted run would have produced — DataLoader worker processes and, under DDP,
collective timing reintroduce nondeterminism a saved RNG state can't fully pin down. Resuming
with a different `--nproc_per_node`/`world_size` than the interrupted run is supported (DDP
re-shards triples for whatever `world_size` is active) but only a same-`world_size` resume is
treated as reproducible.

## Multi-GPU training

Single-node, multiple GPUs, standard PyTorch `DistributedDataParallel` (DDP) — one process
per GPU, each holding a full replica of the model. That's the right fit here: KGE embedding
tables (num_entities × embedding_dim) are large but not so large they need to be split across
devices for anything up to FB15k-237/WN18RR scale, so plain data parallelism buys the speedup
without the complexity of sharding the embedding table itself.

**Launch, not a new flag.** The framework doesn't add a `--gpus N` orchestration path in the
CLI — that's fragile (subprocess-spawning-subprocess, inherited env, signal handling). Instead
`Trainer` is written to run correctly either way, and multi-GPU is purely a launch-time choice:

```
# single GPU / CPU — unchanged
graphembed train --config transe_fb15k237.yaml

# 4 GPUs on one node
torchrun --nproc_per_node=4 -m graphembed train --config transe_fb15k237.yaml
```

`Trainer.__init__` checks `WORLD_SIZE` (set by `torchrun`, absent otherwise). When it's `> 1`:
`torch.distributed.init_process_group(backend="nccl")`, `torch.cuda.set_device(LOCAL_RANK)`,
and the model is wrapped in `DistributedDataParallel(model, device_ids=[local_rank])`. When
it's unset, every line of that is skipped and the code path is exactly what exists today — no
new required config fields, and single-GPU users see no change.

**What changes per rank:**

| Concern | Behavior under DDP |
|---|---|
| Triple sharding | each rank's loader gets a disjoint `1/world_size` slice of the training triples per epoch (a `DistributedSampler`-equivalent over the triple tensor, reshuffled each epoch with the epoch number folded into the seed so ranks don't repeat each other's order) |
| Negative sampling RNG | seeded `training.seed + rank`, not the same seed on every rank — otherwise every GPU corrupts triples identically and the extra GPUs add no diversity |
| `dataloader.batch_size` | interpreted as **per-rank**; global batch size is `batch_size × world_size`. `training.optimizer.lr` is not auto-scaled — scaling it (e.g. linearly with world size) is left to the user, noted in the config's doc comment rather than done implicitly, since silent LR changes are a common source of "why did accuracy drop on more GPUs" bugs |
| Gradient sync | handled by DDP's backward-hook all-reduce — no manual code in the training step |
| Loss logging | each rank's local loss is all-reduced (mean) before it's logged, so the printed/CSV'd number reflects the global batch, not rank 0's local slice |
| Evaluation | runs on **rank 0 only**, against the full (unsharded) validation set. DDP keeps all replicas' weights identical after each sync, so rank 0's copy is representative — this avoids needing a distributed top-k/ranking all-gather, which is real complexity filtered MRR doesn't need here. Other ranks sit at a barrier until rank 0's metric — and the early-stopping decision computed from it — is broadcast back (see next row) |
| Early stopping decision | computed on rank 0 only (it's the only rank with the metric); the resulting `should_stop` bool is **broadcast to every rank** via `torch.distributed.broadcast` right after evaluation, before any rank starts the next epoch. Without this, rank 0 could exit `Trainer.fit()`'s loop while other ranks proceed into another epoch's backward pass and block forever on DDP's all-reduce waiting for a peer that already left — the broadcast is what keeps every rank's loop condition in agreement |
| Checkpointing | rank 0 only writes both `best.pt` and `last.pt`, unwrapping `.module` first so each holds a plain model state dict (the registered `ScoringModel`/PyG `KGEModel` subclass, not the DDP wrapper) — `best.pt` is loadable by the single-GPU `evaluate`/`export` commands with no DDP-awareness required. On `--resume`, every rank loads the same `last.pt` before the model is re-wrapped in DDP, so all replicas start from identical weights and optimizer state regardless of `world_size` |
| Console/CSV logging | rank 0 only; other ranks stay silent to avoid `world_size`-way duplicate log lines |

**Explicitly not covered by this plan** — flagged the same way the encoder seam is, as a
later extension if the need arises, not built now:

- **Multi-node** training (multiple machines) — the same DDP code works with `torchrun
  --nnodes` given a rendezvous endpoint, but isn't tested or tuned for here
- **Embedding-parallel sharding** — splitting the entity table itself across GPUs (à la
  PyTorch-BigGraph), needed only if `num_entities × embedding_dim` stops fitting in one GPU's
  memory. None of the five [test datasets](#test-datasets) reach that scale; this stays a
  documented gap rather than a speculative abstraction until a real graph needs it

## Evaluation

PyG's `KGEModel.test()` computes raw, tail-only ranks — it scores the true tail against every
entity with no exclusion of other true triples, and never ranks the head side. That's not the
standard filtered KGE protocol this framework targets, so `training/metrics.py` owns evaluation
directly: it reuses the model's `score()` (the same function [negative sampling](#dataloader--negative-sampling)
uses for training loss) but does its own bidirectional ranking, with an optional filter.

`evaluation.filtered` (default `true`) toggles whether other known-true triples are excluded
from the candidate ranking before the target triple's rank is read off — the standard
"filtered" setting from Bordes et al. (2013). Setting it `false` gives the raw setting instead
(every entity is a candidate, true triples included) — useful against a paper reporting raw
numbers, or as a cheap check that skips building the filter index.

**Filter index** — built once, before evaluation starts, from *all* triples (train + val + test
combined; filtering only within the split under test would under-count legitimate corruptions
that appear in other splits):

```python
tails_seen = defaultdict(set)   # (head, rel)  -> {every tail seen with this (head, rel)}
heads_seen = defaultdict(set)   # (rel, tail)  -> {every head seen with this (rel, tail)}
for h, r, t in all_triples:
    tails_seen[(h, r)].add(t)
    heads_seen[(r, t)].add(h)
```

**Ranking a triple** `(h, r, t)` — computed once per side, per test triple:

1. **Tail-side rank** — score `(h, r, t')` for every candidate entity `t'`, in chunks of
   `evaluation.eval_batch_size` candidates per forward pass (bounds peak memory at benchmark
   scale — FB15k-237 has 14,541 candidates per triple). If `filtered`, set the score of every
   `t' ∈ tails_seen[(h, r)] \ {t}` to `-inf` before ranking, so another true tail can't outrank
   the target. Rank = 1-indexed position of `t` in the descending-score order.
2. **Head-side rank** — symmetric: score `(h', r, t)`, filter `heads_seen[(r, t)] \ {h}` if
   `filtered`.

Both ranks from every test triple are pooled into one list (`2 × num_test_triples` ranks total)
— the standard convention, not two metrics averaged together. From that pooled list:

- **MRR** = mean of `1 / rank`
- **Hits@k** = fraction of ranks `≤ k`, computed once per requested `k` from the same rank list
  (not a separate O(num_nodes) pass per `k`)

`evaluation.metrics` still selects which of MRR / Hits@1/3/10 get logged and checked by early
stopping; every value in that list is read from the same pooled, optionally-filtered rank
computation above, so requesting more metrics costs nothing extra.

## Export

At the end of a run — or from a checkpoint, without retraining — `export/exporter.py` writes:

| File | Contents |
|---|---|
| `entity_embeddings.{pt,csv}` | entity vectors, row *i* = node index *i* |
| `relation_embeddings.{pt,csv}` | relation vectors, row *i* = relation-type index *i* (if `save_relation_embeddings`) |
| `id_map.json` | index → original id, from `node_mapping_path` / `relation_mapping_path` if the config supplied them |
| `run_metadata.json` | resolved config, final metrics, timestamp, package versions — enough to reproduce or audit the run |

`output.formats` controls whether tensors land as `.pt` (fastest round-trip into more Torch
code), `.npy`, or `.csv` (human-inspectable, joinable in a notebook or spreadsheet); any
combination can be requested at once.

## CLI

```
graphembed train    --config transe_fb15k237.yaml
graphembed train    --config transe_fb15k237.yaml --resume ckpt/last.pt
graphembed evaluate --config transe_fb15k237.yaml --checkpoint ckpt/best.pt
graphembed export   --config transe_fb15k237.yaml --checkpoint ckpt/best.pt
```

`train` runs the full pipeline and exports at the end; `--resume` continues an interrupted run
from `last.pt` instead of starting a fresh epoch loop (see [Training](#training)). `evaluate`
and `export` reload a checkpoint's weights against the same config, for re-scoring or
re-exporting without paying for another training run.

## Extending it

Adding a second scoring function — DistMult, say — touches exactly one new file:

1. Subclass PyG's scoring class together with `ScoringModel`, as with `TransE(PyGTransE,
   ScoringModel)`, implementing `score()`, in `models/distmult.py`
2. Decorate it `@register_model("distmult")`
3. Point `model.name: distmult` in a config — data, loader, trainer, and export are untouched

Two further seams are deliberately left open, not built:

- **Encoder/decoder split** — a future `encoder:` config block (e.g. an R-GCN) could sit
  alongside `model:` and produce the node features TransE scores, instead of TransE learning
  free embedding tables directly. The registry pattern is what makes that additive rather than
  a rewrite.
- **Export sinks** — pushing embeddings to a vector store (Milvus, pgvector) is a second
  `Exporter` implementation, not a change to training.

## Test datasets

Five datasets, each exercising a different part of the pipeline, at a scale matched to how
often its tier runs. The first two are checked into the repo (no network access needed for
CI); the last three are real PyG-bundled KG benchmarks downloaded into a gitignored cache on
first use.

Per-commit tiers (datasets 1–3) also don't require a GPU runner: their configs set
`training.device: auto`, which resolves to `cpu` when `torch.cuda.is_available()` is false (see
[Configuration](#configuration)). The nightly and manual tiers (datasets 4–5) are expected to
run where `cuda` is actually available.

| # | Dataset | Source | Scale (entities / relations / triples) | Tier | Exercises |
|---|---|---|---|---|---|
| 1 | **Synthetic toy KG** | generated by `tests/fixtures/synthetic.py`, no download | 20 / 3 / ~60 | Unit + integration, every commit | the core `train → export` path; hand-injected edge cases (an isolated node, a node with only one relation, a duplicate triple) that real datasets won't reliably contain |
| 2 | **Hetero toy fixture** | hand-authored `HeteroData`, committed as `tests/fixtures/hetero_toy.pt` | 3 node types / 4 edge types / ~40 | Unit, every commit | the `HeteroData` → homogeneous coercion path — unifying per-type node ids into one index space and per-type edges into a single `edge_type` vocabulary |
| 3 | **AIFB** | `torch_geometric.datasets.Entities(name="AIFB")` | 8,285 / 90 / ~29,043 | Integration, every commit (cached) | a real, externally-built multi-relational graph the framework didn't construct — validates `load_pyg_data()` against data it has no control over, at a size still fast enough for per-commit CI |
| 4 | **WN18RR** | `torch_geometric.datasets.WordNet18RR` | 40,943 / 11 / ~93,003 | Regression, nightly / opt-in | a full training run at benchmark scale; asserts filtered MRR/Hits@k clears a fixed floor, catching a training-loop or loss regression unit tests can't see |
| 5 | **FB15k-237** | `torch_geometric.datasets.FB15k_237` | 14,541 / 237 / ~272,115 | Benchmark/demo, manual | the dataset behind `examples/configs/transe_fb15k237.yaml`; run by hand to check throughput/memory and to compare filtered MRR against published TransE numbers |

Datasets 3–5 are fetched by `torch_geometric.datasets` into `data/.cache/` (gitignored) the
first time a test in that tier runs, and reused after that — no dataset beyond the two fixture
files is ever committed to the repo.

## Testing strategy

- **Unit** — config validation edge cases (missing `edge_type`, unknown `model.name`, split
  fractions that don't sum to 1), negative-sampling shape/index correctness (per-negative
  head/tail assignment under `corrupt: both`), filter-index correctness and filtered-vs-raw rank
  divergence on a hand-checked tiny example, registry lookup errors; run against datasets 1 and 2
- **Integration** — `train → export` for 2 epochs against datasets 1–3; asserts output files
  exist, embedding shapes match `(num_nodes, embedding_dim)`, and no metric is NaN
- **Regression** — dataset 4 (WN18RR) trained to convergence on a schedule, not per-commit;
  asserts filtered MRR clears a fixed floor
- **Benchmark** — dataset 5 (FB15k-237) run manually via the example config; not asserted in
  CI, used to sanity-check performance and accuracy against the published TransE baseline

## Assumptions to confirm

These follow from treating the graph as multi-relational (the framing this design was built
against) — worth an explicit yes before implementation starts:

- The input file is one `torch.save`d PyG `Data`/`HeteroData` object, not a directory or an
  `InMemoryDataset` class
- `edge_type` is required; the framework raises a config error rather than guessing when it's
  absent
- Transductive only — every entity is present at train time. Scoring an entity unseen during
  training is out of scope for v1
- Edges are directed triples: if the graph is conceptually undirected, both directions must
  already be present in `edge_index`/`edge_type` — the loader will not add reverse edges
  implicitly
