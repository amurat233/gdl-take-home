# Codebase Walkthrough

A high-level tour of the project for someone reading the code for the
first time. The companion file [TRAINING.md](TRAINING.md) is the
paper-grade replication spec; this file is for orientation.

## The big picture

The codebase implements the five-cell body-order x parity taxonomy
from the report. Every experiment is:

1. Build one of five message-passing layer variants.
2. Wrap it in a shared 4-layer MPNN backbone with residuals, mean
   pooling, and a linear head.
3. Train on one of three tasks: QM9 scalar regression, ChIRo R/S
   classification, or ChIRo enantiomer-pair docking ranking.

The whole thing is deliberately flat. No packages, no abstraction
layer, no config framework - just eight Python files in `src/`.

## Directory layout

```
Take Home/
├── CODEBASE.md           <- you are here
├── TRAINING.md           <- paper-grade replication spec
├── report.md             <- the written report
└── src/
    ├── pyproject.toml    <- uv-managed deps
    ├── .python-version   <- 3.11
    ├── uv.lock
    ├── README.md         <- short project readme (overlaps with this file)
    ├── device.py         <- device picker, safe eigh, seed_everything
    ├── features.py       <- distance / signed volume / LRF primitives
    ├── models.py         <- 3 MessagePassing layers + shared MPNN backbone
    ├── data.py           <- QM9 and ChIRo loaders + transforms
    ├── train.py          <- train/eval loops, metrics, run_experiment,
    │                        MODEL_CONFIGS registry
    ├── run_qm9.py        <- CLI entry point for QM9
    ├── run_chiro.py      <- CLI entry point for ChIRo (rs / docking)
    ├── test_features.py  <- invariance sanity tests
    └── data/             <- QM9 auto-downloads here; drop ChIRo pickles in ChiRo/
```

## The five model cells

`train.MODEL_CONFIGS` is the single source of truth that enumerates
the five non-empty cells of the body-order x parity taxonomy from the
report:

| config key             | layer class          | parity                  |
|------------------------|----------------------|-------------------------|
| `body_2_parity_off`    | `DistanceLayer`      | vacuous at body 2       |
| `body_4_parity_on`     | `SignedVolumeLayer`  | `parity_sensitive=True` |
| `body_4_parity_off`    | `SignedVolumeLayer`  | `parity_sensitive=False`|
| `body_n_parity_off`    | `LRFLayer`           | all 8 sign-flip frames  |
| `body_n_parity_on`     | `LRFLayer`           | 4 right-handed frames   |

Body-order 3 is absent on theoretical grounds (report Section 3.3:
no parity-sensitive scalar exists below body 4). There is no
`body_2_parity_on` because parity sensitivity is vacuous at body 2.

## How a typical run flows

Taking `run_qm9.py --config body_4_parity_on --seed 0` as the example:

1. **Device selection** ([device.py:19](src/device.py:19))
   Picks MPS > CUDA > CPU. MPS is the default on Mac.

2. **Data loading** ([data.py:51](src/data.py:51))
   `load_qm9_split` downloads QM9 into `src/data/QM9/`, applies
   `SetTarget(0)` (dipole moment) and `PrecomputeChi` (CIP-ordered
   signed volume per atom) as PyG transforms, then does a
   deterministic seeded `torch.randperm` to carve out
   1000/1000/1000 train/val/test. The target is z-scored using
   train-only statistics; the raw `(mean, std)` is returned so the
   trainer can denormalise MAE back into physical units.

3. **Experiment orchestration** ([train.py:169](src/train.py:169))
   `run_experiment` takes the config key, looks up the layer class and
   kwargs in `MODEL_CONFIGS`, builds an `MPNNModel`, and runs the
   optimiser / scheduler / loss appropriate for the task:
   - `regression`: MSE loss, MAE metric (denormalised).
   - `classification`: BCE-with-logits, ROC-AUC metric.
   - `ranking`: MSE loss on z-scored target, pair-wise ranking-accuracy
     metric via `ranking_accuracy(model, loader, device)`.
   Every epoch: one `train_epoch`, one eval, update the best-val and
   test-at-best checkpoints, step the scheduler. Returns the best
   numbers, full history, and the best state-dict.

4. **Result append** ([run_qm9.py:52](src/run_qm9.py:52) /
   [run_chiro.py:89](src/run_chiro.py:89))
   One CSV row per invocation. No pickles, no logging framework.

## The message-passing layers

All three layers are `torch_geometric.nn.MessagePassing` subclasses
and share:

- Add-aggregation (`aggr="add"`).
- Two-layer MLPs for `message` and `update` with `BatchNorm1d` +
  `ReLU`.
- A `layer_inputs(data)` hook so the shared backbone can stay
  layer-agnostic (no `isinstance` branching at forward time).

### `DistanceLayer` (2-body)
Standard PaiNN-style distance-only GNN. Message =
`mlp_msg([h_i, h_j, ||r_i - r_j||, e_ij])`. This is the baseline;
parity is vacuous at body 2 (there is no pseudoscalar you can build
from two points).

### `SignedVolumeLayer` (4-body)
Adds per-atom `chi_i, chi_j` to the message. `chi_i` is the signed
triple product `v_1 . (v_2 x v_3)` for `v_k = pos[cip_idx_k] - pos_i`,
computed once upfront by the `PrecomputeChi` transform so PyG batching
is trivial (no manual node-index offsetting).

The `parity_sensitive` toggle is implemented by the dead-simple trick
of feeding `|chi|` instead of `chi` in the parity-off variant.
Algebraically that collapses the pseudoscalar to a true scalar at the
same body order, so the layer remains 4-body but loses chirality
sensitivity.

### `LRFLayer` (n-body, frame-averaged)
The heavyweight. Builds a local reference frame (LRF) per atom via
the eigendecomposition of the neighbour covariance
`Sigma_i = mean_{j in N(i)} r_ij r_ij^T`, then averages the message
over a set of sign-flipped copies of that frame:

- `parity_sensitive=False`: average over all 8 sign-flip frames ->
  E(3)-invariant (chirality-blind).
- `parity_sensitive=True`: average over the 4 right-handed frames
  (`SIGN_FLIP_SIGNS.prod(dim=1) > 0`) -> SE(3)-invariant
  (chirality-aware).

Frames are recomputed every forward pass from raw positions (report
Section 3.5) but the eigendecomp itself is detached (Frame Averaging
treats it as non-differentiable preprocessing; Puny et al. 2022).
Degenerate covariances (smallest eigenvalue gap below `eig_tol`) are
flagged and their projections zeroed.

One non-obvious thing: the `super().__init__(node_dim=0)` is required
because the frames tensor is `(N, K, 3, 3)` and PyG's default
`node_dim=-2` would pick the eigvec axis (size 3) and complain it
doesn't match the number of nodes.

## Where to look for common changes

- **Change the optimiser, loss, or schedule:** `run_experiment` in
  [src/train.py:219](src/train.py:219).
- **Add a new QM9 target:** pass `--target <0..18>` to
  `run_qm9.py`; `SetTarget` picks the column, the rest is automatic.
- **Add a new model cell:** register a new key in `MODEL_CONFIGS`
  ([src/train.py:156](src/train.py:156)) pointing at a layer class
  with a `layer_inputs(data)` method returning the forward kwargs.
  The backbone needs no changes.
- **Change the ChIRo featurisation:** `_mol_to_data` in
  [src/data.py:134](src/data.py:134) (11-dim atom one-hot, 4-dim bond
  one-hot). If you bump `in_dim` or `edge_dim`, pass the new values
  through the `MPNNModel` constructor in `run_experiment` -
  currently they're wired through default kwargs.
- **Debug an MPS-only numerical issue with eigendecomp:**
  [src/device.py:28](src/device.py:28) already routes through CPU
  with a detach; read the docstring there before changing it.

## Invariance tests

[src/test_features.py](src/test_features.py) is short and worth
reading. It encodes the exact spec of what each primitive should do
under rotation and reflection:

- Signed volume: SO(3)-invariant, flips sign under reflection.
- LRF with 8 frames: E(3)-invariant (rotation AND reflection).
- LRF with 4 right-handed frames: SO(3)-invariant; reflection **must**
  change the projection set (otherwise the LRF would be
  chirality-blind, defeating the parity-on variant).

If you change anything in `features.py` or the sign-flip table, run
these first.

## Conventions and gotchas

- **`chi` is stored per-node** (`(N, 1)`) so PyG batching just works.
  If you ever train on reflected molecules, you must re-run
  `PrecomputeChi` after reflection - `chi` is **not** recomputed from
  `pos` at the layer.
- **CIP proxy, not full CIP-2013.** We use
  `Chem.CanonicalRankAtoms(mol, breakTies=False)` after
  `Chem.AssignStereochemistry(cleanIt=True, force=True)`. This is the
  standard shortcut used by MolKGNN and ChIRo; the caveat is
  documented in report Section 6.2.
- **Covalent graph only on QM9.** No `CompleteGraph` transform (report
  Section 4.1). If you ever need long-range edges, this is the place.
- **RDKit pinned `<2025`.** RDKit 2026 fails to parse some QM9 SDF
  entries through PyG's loader. Do not bump without re-smoke-testing
  QM9 download.
- **Ranking accuracy scores exact ties as incorrect**
  ([src/train.py:94](src/train.py:94)). A parity-insensitive model
  produces identical predictions for enantiomer pairs, so every pair
  is a tie and accuracy can sit below 0.5 on the conservative
  convention.
- **Eigendecomp is detached** inside `eigh_safe`. This matters if you
  ever want to backprop through the LRF - you'd have to change
  `device.py` first.

## Running things

```bash
cd src
uv python pin 3.11
uv sync

# invariance tests (always run first if you touched features.py)
uv run pytest test_features.py

# one QM9 run
uv run python run_qm9.py --config body_4_parity_on --seed 0

# one ChIRo R/S run
uv run python run_chiro.py --task rs --config body_4_parity_on --seed 0 --epochs 50

# one ChIRo docking run
uv run python run_chiro.py --task docking --config body_n_parity_on --seed 0 --epochs 50
```

Results append (not overwrite) to `results_qm9.csv` /
`results_chiro.csv` in the working directory. See
[TRAINING.md](TRAINING.md) for the exhaustive hyperparameter table
and the full sweep commands.
