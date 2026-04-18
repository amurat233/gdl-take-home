# gdl-parity

Scaffolding for *Parity, Not Just Body Order: A Hierarchy of Geometric Features
for Chirality-Sensitive Molecular Property Prediction*.

Five models on a shared `InvariantMPNNLayer`-style backbone, one per
non-empty cell of the body-order x parity taxonomy from the report:

| config key             | body order | parity-sensitive | geometric feature                              |
|------------------------|------------|------------------|------------------------------------------------|
| `body_2_parity_off`    | 2-body     | no               | `||r_ij||`                                     |
| `body_4_parity_on`     | 4-body     | yes              | CIP-ordered signed volume `chi_i, chi_j`       |
| `body_4_parity_off`    | 4-body     | no               | `|chi_i|, |chi_j|`                             |
| `body_n_parity_off`    | n-body     | no               | covariance LRF, FA over all 8 sign-flip frames |
| `body_n_parity_on`     | n-body     | yes              | covariance LRF, FA over 4 right-handed frames  |

Body order 3 is absent from the table: report Section 3.3 proves no
parity-sensitive scalar exists below 4-body. There is no `body_2_parity_on`
because parity sensitivity is vacuous at body 2.

## Status

**Done**
- All five models (`DistanceLayer`, `SignedVolumeLayer` with both parity
  toggles, `LRFLayer` with both parity toggles) implemented on the shared
  `MPNNModel` backbone.
- `PrecomputeChi` transform + z-score target normalisation (QM9 regression,
  docking top-score).
- Training loop, eval loop, `run_experiment` orchestrator.
- `prepare_data.py` writes self-describing prepared `.pt` files for all
  three tasks to `data/processed/`; training scripts read them directly
  and error out if missing.
- `run_qm9.py` / `run_chiro.py` CLIs + CSV result append.
- `sweep.py` batch runner with CSV-based resume (re-run the same sweep
  after a Colab disconnect and it skips already-completed rows).
- Invariance sanity tests (`test_features.py`) — all passing.
- Device helper (MPS > CUDA > CPU), safe eigendecomp for MPS.
- End-to-end smoke-tested on QM9 (1 epoch per config on Apple MPS).

## Layout

Flat, 10 files, no packages:

```
src/
├── pyproject.toml       # uv-managed deps
├── .python-version      # 3.11
├── device.py            # get_device, eigh_safe, seed_everything
├── features.py          # pairwise_distance, signed volume + CIP, covariance LRF
├── models.py            # DistanceLayer / SignedVolumeLayer / LRFLayer + MPNNModel
├── data.py              # prepared-file schema, load_prepared, make_loaders, prepare_{qm9,chiro}
├── train.py             # train/eval loops, metrics, run_experiment, MODEL_CONFIGS
├── prepare_data.py      # one-shot preprocessing CLI for QM9 + ChIRo
├── run_qm9.py           # entry point for QM9 experiments
├── run_chiro.py         # entry point for ChIRo R/S + docking experiments
├── sweep.py             # batch runner (report sweep = 5 configs x 3 seeds x 3 tasks)
└── test_features.py     # invariance sanity checks
```

## Setup (uv)

All `uv` commands must be run from inside `src/`.

```bash
cd src
uv python pin 3.11
uv sync
```

## Prepare data (run this first)

Training scripts never touch the raw datasets directly. Everything goes
through one preprocessing step that writes self-describing `.pt` files to
`data/processed/`:

```
data/processed/
├── rs.pt                # ChIRo R/S classification
├── docking.pt           # ChIRo enantiomer docking
└── qm9_target0.pt       # QM9 target 0 = dipole moment mu
```

Each file is a `torch.save`'d dict with its own `data_seed` / `max_per_split`
/ `target` / `mean` / `std` / `sizes` metadata plus the three split lists
(`train`, `val`, `test`) of PyG `Data` objects with chi precomputed.
Training scripts read this dict, use the embedded stats, and log the meta
fields into the results CSV — so `data_seed` lives in exactly one place
and never has to be plumbed through CLI flags on every run.

QM9 downloads automatically on first use via PyG into `data/QM9/`. The
Adams et al. (2022) ChIRo pickles must be placed directly in
`data/ChiRo/` with their original filenames (starting with
`train_RS_classification_enantiomers_MOL_...`,
`validation_RS_classification_enantiomers_MOL_...`,
`test_RS_classification_enantiomers_MOL_...`, and the corresponding
`*_small_enantiomers_stable_full_screen_docking_MOL_margin3_*.pkl` files).
Optical-rotation data is not included: it must be extracted from Reaxys
(see appendix of Adams et al., 2022) and is replaced here by the docking
ranking task, which uses only publicly redistributable data.

```bash
cd src

# Prepare everything with defaults (rs + docking with max_per_split=5000,
# qm9 target 0 with 1k/1k/1k splits, data_seed=0):
uv run python prepare_data.py --all

# Or prepare a single dataset with custom knobs:
uv run python prepare_data.py --dataset rs      --max-per-split 5000 --data-seed 0
uv run python prepare_data.py --dataset docking --max-per-split 5000 --data-seed 0
uv run python prepare_data.py --dataset qm9     --target 0           --data-seed 0
```

`--max-per-split` subsamples each ChIRo split (default 5000; pass `-1`
for all rows). For docking, subsampling happens at the enantiomer-pair
level so both members of every retained pair survive (required for
ranking evaluation). Pass `--force` to overwrite an existing prepared
file. The prepared files are small enough to commit / upload to Drive
for a reproducible run.

## Run QM9

```bash
cd src

# Invariance sanity tests for the geometric features
uv run pytest test_features.py
# (or directly)
uv run python test_features.py

# 2-epoch smoke test on QM9 dipole moment with the distance baseline
uv run python run_qm9.py --config body_2_parity_off --seed 0 --epochs 2

# Full 100-epoch run
uv run python run_qm9.py --config body_n_parity_on --seed 0

# All five configs, single seed:
for cfg in body_2_parity_off body_4_parity_on body_4_parity_off body_n_parity_off body_n_parity_on; do
  uv run python run_qm9.py --config "$cfg" --seed 0
done
```

Results append to `results_qm9.csv`. Pass `--cpu` to force CPU; otherwise
the script picks MPS (MacBook) > CUDA > CPU. Override the prepared-file
location with `--data-path PATH`.

## Run ChIRo (R/S + docking)

```bash
cd src

# R/S binary classification (BCE loss, ROC-AUC + accuracy)
uv run python run_chiro.py --task rs --config body_4_parity_on --seed 0 --epochs 50

# Enantiomer docking (MSE loss on z-scored top_score,
# pairwise ranking accuracy per Adams et al.)
uv run python run_chiro.py --task docking --config body_n_parity_on --seed 0 --epochs 50
```

Results append to `results_chiro.csv`. `max_per_split` and `data_seed`
are read from the prepared file and logged into every row.

Featurisation is intentionally simpler than ChIRo's 52-dim atom / 14-dim
bond encoding — see https://github.com/keiradams/ChIRo for the
reference — since the experiments in this report only compare our five
conditions against each other, not against external baselines. Node
features are an 11-dim atomic-number one-hot over
`[C, H, N, O, F, P, S, Cl, Br, I, Other]`; edge features are a 4-dim
bond-type one-hot over `[SINGLE, DOUBLE, TRIPLE, AROMATIC]`.

## Run the full report sweep

`sweep.py` runs the 45-experiment sweep (5 configs x 3 seeds x 3 tasks)
defined in Section 4.4 of the report and is idempotent — re-running the
same sweep skips rows already present in `results_qm9.csv` /
`results_chiro.csv`, so a Colab disconnect just means re-running the
cell.

```bash
cd src
uv run python prepare_data.py --all          # once
uv run python sweep.py --results-dir results # on Colab: point at a Drive folder
```

## Notes

- QM9 uses the covalent graph (no `CompleteGraph` transform), per report
  Section 4.1.
- `data.chi` is precomputed once per sample in the `PrecomputeChi` transform
  and stored as a `(N, 1)` node-level tensor so PyG batches it trivially.
  If you later train on *reflected* molecules to empirically verify parity,
  the transform needs to be re-run after reflecting positions (chi is not
  recomputed from `pos` at the layer).
- CIP ordering uses `Chem.CanonicalRankAtoms(mol, breakTies=False)` as a
  proxy for full CIP-2013 (the standard shortcut in MolKGNN / ChIRo). See
  report Section 6.2 for the limitation caveat.
- LRF frames are recomputed from raw positions every forward pass (report
  Section 3.5); the eigendecomposition is detached (matches Puny et al.).
- RDKit is pinned `<2025` because RDKit 2026 fails to parse some QM9 SDF
  entries via PyG's dataset loader.
