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

**Stubbed (raises `NotImplementedError`)**
- `data.load_chiro_rs` — ChIRo R/S classification loader.
- `data.load_chiro_optrot` — ChIRo optical-rotation regression loader.
- There is no `run_chiro.py` yet; it will be added alongside these loaders.

## Layout

Flat, 8 files, no packages:

```
src/
├── pyproject.toml       # uv-managed deps
├── .python-version      # 3.11
├── device.py            # get_device, eigh_safe, seed_everything
├── features.py          # pairwise_distance, signed volume + CIP, covariance LRF
├── models.py            # DistanceLayer / SignedVolumeLayer / LRFLayer + MPNNModel
├── data.py              # QM9 loader + transforms (ChIRo stubbed)
├── train.py             # train/eval loops, metrics, run_experiment, MODEL_CONFIGS
├── run_qm9.py           # entry point for QM9 experiments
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

## ChIRo datasets (not yet wired up)

Adams et al. (2022) publish the R/S and optical-rotation splits used in the
report's primary experiments. Instructions for when you turn the stubs in
`data.py` into real loaders:

1. Download the split files from the canonical Figshare link in the paper:
   **https://figshare.com/s/e23be65a884ce7fc8543**

   This contains the contrastive-learning, R/S classification, and
   enantiomer-docking splits. Optical rotation data is **not** provided —
   it must be extracted from Reaxys (see appendix of Adams et al., 2022).

2. Drop the archive's contents into a directory at `src/data/ChIRo/` so
   that the layout mirrors the upstream repo's expectation of
   `final_data_splits/`:

   ```
   src/data/ChIRo/final_data_splits/
       <R/S splits>
       <optrot splits, once you have them>
   ```

3. Reference implementation to port from (featurisation, splits, data
   classes): **https://github.com/keiradams/ChIRo**.

4. Replace the `raise NotImplementedError(...)` in `data.load_chiro_rs` /
   `data.load_chiro_optrot` with real loaders that return the same
   `(train_loader, val_loader, test_loader, mean, std)` tuple shape as
   `load_qm9_split` (set `mean, std = 0.0, 1.0` for classification). The
   existing `run_experiment(...)` already supports `task="classification"`
   (BCE + ROC-AUC) and `task="optrot"` (MSE + MAE + sign accuracy), so no
   changes needed on the training side.

5. Add a thin `run_chiro.py` mirroring `run_qm9.py` (argparse --config
   --seed --epochs --task {rs, optrot}).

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
