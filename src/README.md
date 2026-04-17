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
- QM9 loader + `PrecomputeChi` transform + z-score target normalisation.
- Training loop, eval loop, `run_experiment` orchestrator, `run_qm9.py` CLI,
  CSV result append.
- Invariance sanity tests (`test_features.py`) — all passing.
- Device helper (MPS > CUDA > CPU), safe eigendecomp for MPS.
- End-to-end smoke-tested on QM9 (1 epoch per config on Apple MPS).

**Done (ChIRo)**
- `data.load_chiro_rs` — R/S binary classification (target `RS_label_binary`).
- `data.load_chiro_docking` — enantiomer-pair docking ranking
  (target `top_score`, evaluated as pairwise ranking accuracy per Adams et al.).
- `run_chiro.py` CLI mirroring `run_qm9.py` with `--task {rs, docking}`.

## Layout

Flat, 8 files, no packages:

```
src/
├── pyproject.toml       # uv-managed deps
├── .python-version      # 3.11
├── device.py            # get_device, eigh_safe, seed_everything
├── features.py          # pairwise_distance, signed volume + CIP, covariance LRF
├── models.py            # DistanceLayer / SignedVolumeLayer / LRFLayer + MPNNModel
├── data.py              # QM9 + ChIRo (R/S, docking) loaders + transforms
├── train.py             # train/eval loops, metrics, run_experiment, MODEL_CONFIGS
├── run_qm9.py           # entry point for QM9 experiments
├── run_chiro.py         # entry point for ChIRo R/S + docking experiments
└── test_features.py     # invariance sanity checks
```

## Setup (uv)

All `uv` commands must be run from inside `src/`.

```bash
cd src
uv python pin 3.11
uv sync
```

## Run QM9 (works today)

```bash
cd src

# Invariance sanity tests for the geometric features
uv run pytest test_features.py
# (or directly)
uv run python test_features.py

# 2-epoch smoke test on QM9 dipole moment with the distance baseline
uv run python run_qm9.py --config body_2_parity_off --seed 0 --epochs 2

# Full 100-epoch run (1k/1k/1k QM9 split, target 0 = dipole moment mu)
uv run python run_qm9.py --config body_n_parity_on --seed 0

# All five configs, single seed:
for cfg in body_2_parity_off body_4_parity_on body_4_parity_off body_n_parity_off body_n_parity_on; do
  uv run python run_qm9.py --config "$cfg" --seed 0
done
```

Results append to `results_qm9.csv`. Pass `--cpu` to force CPU; otherwise
the script picks MPS (MacBook) > CUDA > CPU.

QM9 downloads automatically on first run via PyG into `src/data/QM9/`.

## Run ChIRo (R/S + docking)

The Adams et al. (2022) pickled splits must be placed directly in
`src/data/ChiRo/` with their original filenames (starting with
`train_RS_classification_enantiomers_MOL_...`,
`validation_RS_classification_enantiomers_MOL_...`,
`test_RS_classification_enantiomers_MOL_...`, and the corresponding
`*_small_enantiomers_stable_full_screen_docking_MOL_margin3_*.pkl` files).
Processed PyG caches are written to `src/data/ChiRo/processed/{rs,docking}/`.

```bash
cd src

# R/S binary classification (BCE loss, ROC-AUC + accuracy)
uv run python run_chiro.py --task rs --config body_4_parity_on --seed 0 --epochs 50

# Enantiomer docking (MSE loss on z-scored top_score,
# pairwise ranking accuracy per Adams et al.)
uv run python run_chiro.py --task docking --config body_n_parity_on --seed 0 --epochs 50
```

`--max-per-split` subsamples each split (default 5000; `-1` for all). For
docking, subsampling happens at the enantiomer-pair level so both members
of every retained pair survive (required for ranking evaluation).
Optical-rotation data is not included: it must be extracted from Reaxys
(see appendix of Adams et al., 2022) and is replaced here by the docking
ranking task, which uses only publicly redistributable data.

Featurisation is intentionally simpler than ChIRo's 52-dim atom / 14-dim
bond encoding — see https://github.com/keiradams/ChIRo for the
reference — since the experiments in this report only compare our five
conditions against each other, not against external baselines. Node
features are an 11-dim atomic-number one-hot over
`[C, H, N, O, F, P, S, Cl, Br, I, Other]`; edge features are a 4-dim
bond-type one-hot over `[SINGLE, DOUBLE, TRIPLE, AROMATIC]`.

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
