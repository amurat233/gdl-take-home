# Training Protocol

This document specifies, at a level sufficient for independent
replication, the training, evaluation, and test procedures used for
every model reported in the accompanying paper. It applies to all three
tasks (QM9 regression, ChIRo R/S classification, ChIRo enantiomer-pair
docking ranking) and all five model configurations of the
body-order x parity taxonomy.

## 1. Software environment

- Python: **3.11** (pinned via `.python-version`).
- Package manager: **uv**, resolving the lockfile in [src/uv.lock](src/uv.lock).
- Direct dependencies (from [src/pyproject.toml](src/pyproject.toml)):
  - `torch>=2.5,<2.8`
  - `torch-geometric>=2.6`
  - `numpy>=1.26,<2.2`
  - `scipy>=1.13`
  - `rdkit>=2024.9,<2025` (RDKit 2026 fails to parse certain QM9 SDF
    entries through PyG's QM9 loader, so the upper bound is load-bearing)
  - `scikit-learn>=1.5` (used for `roc_auc_score`)
  - `tqdm>=4.66`
  - `pandas>=3.0.2`
- Development extras: `pytest>=8.0`.

All runs reported were executed on Apple Silicon with the MPS backend;
the device selector in [src/device.py](src/device.py:19) prefers
`mps > cuda > cpu`. `--cpu` forces CPU.

## 2. Reproducibility

Every experiment threads a single integer `seed` through all RNGs.
[`seed_everything`](src/device.py:50) sets:

- `PYTHONHASHSEED`,
- `random.seed`,
- `numpy.random.seed`,
- `torch.manual_seed`,
- `torch.cuda.manual_seed_all` (if CUDA is available),
- `torch.mps.manual_seed` (if MPS is available).

Data-split permutations use a **separate** `torch.Generator` seeded
with the same integer (see [src/data.py:74](src/data.py:74)), so the
1k/1k/1k QM9 split is fully determined by `--seed`. For ChIRo the
subsample of rows (and enantiomer pairs, for docking) is also seeded
deterministically (see [src/data.py:206](src/data.py:206)).

Symmetric eigendecomposition for the LRF construction runs through
[`eigh_safe`](src/device.py:28), which copies the covariance tensor to
CPU, calls `torch.linalg.eigh`, and returns detached eigenvalues and
eigenvectors on the source device. Detaching is load-bearing: Frame
Averaging treats the LRF as a non-differentiable preprocessing step
(Puny et al., 2022), so no gradient flows through the eigendecomp.

## 3. Model configurations

All five models share the `MPNNModel` backbone
([src/models.py:215](src/models.py:215)) and differ only in the
MessagePassing layer class and its instantiation kwargs. The five
configurations are registered in
[`MODEL_CONFIGS`](src/train.py:156):

| config key             | layer class          | parity_sensitive | body order |
|------------------------|----------------------|------------------|------------|
| `body_2_parity_off`    | `DistanceLayer`      | -                | 2          |
| `body_4_parity_on`     | `SignedVolumeLayer`  | `True`           | 4          |
| `body_4_parity_off`    | `SignedVolumeLayer`  | `False`          | 4          |
| `body_n_parity_off`    | `LRFLayer`           | `False`          | n (8 frames)   |
| `body_n_parity_on`     | `LRFLayer`           | `True`           | n (4 frames)   |

### 3.1 Backbone (shared across all five configurations)

From [src/models.py:215](src/models.py:215):

- Input linear projection `lin_in : R^{in_dim} -> R^{emb_dim}`, default
  `in_dim=11, emb_dim=64`.
- `num_layers=4` residual message-passing blocks, each:
  `h_{l+1} = h_l + conv_l(h_l, ...)`.
- `global_mean_pool` over nodes within each graph.
- Linear prediction head `lin_pred : R^{emb_dim} -> R^{out_dim}`,
  `out_dim=1` for every task; outputs are squeezed to shape `(B,)`.

### 3.2 Message / update MLPs (shared across all layers)

From [src/models.py:29](src/models.py:29):

- `mlp_msg = Linear -> BatchNorm1d -> ReLU -> Linear -> BatchNorm1d -> ReLU`.
  Input dimension depends on the layer (see below); hidden and output
  dimensions are both `emb_dim`.
- `mlp_upd = Linear(2*emb_dim -> emb_dim) -> BN -> ReLU -> Linear -> BN -> ReLU`.

Aggregation is **additive** (`aggr="add"`) for all three layers.

### 3.3 Per-layer message inputs

All layers define `layer_inputs(data)` so the backbone is layer-agnostic
(no `isinstance` branching at forward time).

- **`DistanceLayer`** (2-body, parity-off)
  - msg MLP in-dim: `2*emb_dim + 1 + edge_dim = 132`
  - message: `mlp_msg([h_i, h_j, ||r_i - r_j||, e_ij])`
  - update: `mlp_upd([h_i, aggr_out])`
- **`SignedVolumeLayer`** (4-body)
  - msg MLP in-dim: `2*emb_dim + 1 + 2 + edge_dim = 134`
  - If `parity_sensitive=True`: feeds the CIP-ordered signed volume
    `chi_i, chi_j` (pseudoscalar).
  - If `parity_sensitive=False`: feeds `|chi_i|, |chi_j|` (true scalar
    at the same body order). `chi` is precomputed per-sample and stored
    on the Data object by [`PrecomputeChi`](src/data.py:38).
  - message: `mlp_msg([h_i, h_j, ||r_ij||, chi_i, chi_j, e_ij])`
- **`LRFLayer`** (n-body, frame-averaged)
  - msg MLP in-dim: `2*emb_dim + 1 + 3 + edge_dim = 136`
  - Frames are **recomputed every forward pass** from raw positions
    (report Section 3.5). Per atom: compute
    `Sigma_i = mean_{j in N(i)} r_ij r_ij^T` over the covalent
    neighbours ([src/features.py:244](src/features.py:244)); do a
    symmetric eigendecomposition; reorder columns to descending
    eigenvalues; flip the last eigenvector so `det = +1`; enumerate
    sign-flip frames from the table in
    [src/features.py:228](src/features.py:228).
  - `parity_sensitive=False`: average message over all K=8 sign-flip
    frames -> **E(3)-invariant**.
  - `parity_sensitive=True`: average only over the K=4 right-handed
    frames (`SIGN_FLIP_SIGNS.prod(dim=1) > 0`) -> **SE(3)-invariant**
    (chirality-aware).
  - Frames with smallest eigenvalue-gap <= `eig_tol=1e-6` are marked
    invalid and the corresponding message projection is zeroed (see
    [src/models.py:192](src/models.py:192)). `node_dim=0` in the
    `MessagePassing` super-init so PyG's automatic `_i/_j` slicing
    picks the correct axis of the `(N, K, 3, 3)` frames tensor.
  - The K frame copies are stacked along the batch dimension and passed
    through `mlp_msg` in a single call, then reshaped back to
    `(E, K, emb_dim)` and averaged. BatchNorm over the `E*K` batch is a
    symmetric operation over frames and preserves FA invariance (Puny
    et al., 2022).

## 4. Optimisation

The optimiser, schedule, and loss are defined in
[`run_experiment`](src/train.py:169):

- **Optimiser:** `torch.optim.Adam`, `lr=1e-3`, default betas and eps.
- **Scheduler:** `ReduceLROnPlateau(factor=0.9, patience=5,
  min_lr=1e-5)`, stepped on the validation metric every epoch.
  - For regression-style tasks (`regression`, `optrot`): `mode="min"`.
  - For `classification` and `ranking`: `mode="max"`.
- **Loss function:**
  - `regression` / `optrot`: `torch.nn.functional.mse_loss` on the
    (z-scored) target.
  - `classification` (ChIRo R/S):
    `binary_cross_entropy_with_logits` (target cast to float).
  - `ranking` (ChIRo docking): MSE on the z-scored `top_score`; the
    ranking metric itself is evaluated separately, see Section 7.3.
- No weight decay, no dropout, no gradient clipping, no warmup.
- Training proceeds for exactly `n_epochs` epochs. No early stopping:
  we simply checkpoint the best validation score and the test score at
  that epoch.

## 5. Model selection

After each training epoch, the validation metric is computed on the
validation loader. We keep:

1. `best_val` - best validation metric seen so far.
2. `test_at_best` - test metric computed **once** at the epoch that
   achieved the new best validation score, using the same
   `eval_epoch`/`ranking_accuracy` routines.
3. `best_state` - `copy.deepcopy(model.state_dict())` snapshot at the
   best-validation epoch, returned so downstream code (e.g. the extra
   ROC-AUC / accuracy reporting in [src/run_chiro.py:77](src/run_chiro.py:77))
   can reload the best checkpoint for additional metrics.

"Better" is `<` for regression/optrot and `>` for classification /
ranking. Ties are not counted as improvements (the condition uses `<`
or `>`, not `<=`).

## 6. Task 1: QM9 regression

Driver: [src/run_qm9.py](src/run_qm9.py).

### 6.1 Dataset

- Loaded via `torch_geometric.datasets.QM9` into `src/data/QM9/`
  (auto-downloaded on first run).
- **Graph:** the covalent (bond) graph shipped with PyG's QM9 loader.
  No `CompleteGraph` transform is applied (report Section 4.1).
- **Node features** (`data.x`): the 11-dim feature set produced by PyG's
  QM9 loader (the first 5 columns one-hot encode the atom type
  `[F, C, Cl, Br, I]`; the rest are atomic properties). `in_dim=11`.
- **Edge features** (`data.edge_attr`): 4-dim bond-type one-hot
  (`edge_dim=4`).
- **Positions** (`data.pos`): 3D coordinates in Angstrom.
- **Transforms** composed in `load_qm9_split`:
  1. `SetTarget(target_idx)` - pick one scalar column out of QM9's
     19-dim `data.y`. Default `target_idx=0` (dipole moment mu).
  2. `PrecomputeChi()` - build the RDKit mol, call
     `Chem.AssignStereochemistry(mol, cleanIt=True, force=True)`, then
     `Chem.CanonicalRankAtoms(mol, breakTies=False)` as the CIP proxy
     (standard shortcut used by MolKGNN / ChIRo; see report
     Section 6.2). For every atom with >=3 bonded neighbours whose top-3
     CIP ranks are strictly distinct, record the descending-priority
     neighbour triple and compute the signed triple product
     `chi = v1 . (v2 x v3)` with `v_k = pos[cip_idx_k] - pos`. Atoms
     that fail the >=3-neighbour / strict-top-3 test get `chi = 0` and
     the mask drops them. Stored as `(N, 1)` per sample.
  3. `Normalise` - z-score the scalar target using train-split mean/std
     (see Section 6.2).

### 6.2 Splits and normalisation

- Sizes: train/val/test = **1000/1000/1000** molecules
  ([src/data.py:54](src/data.py:54)).
- Permutation is `torch.randperm(len(dataset), generator=g)` with
  `g = torch.Generator().manual_seed(seed)`; first 1000 -> train,
  next 1000 -> val, next 1000 -> test.
- Target normalisation: `y_norm = (y - mean) / std` with `mean, std`
  computed on the **training split only**, after `SetTarget`
  (the per-sample transform pipeline is replaced with
  `Compose([transform, Normalise()])` on each split so the three
  splits share the same train-fit normaliser;
  [src/data.py:89](src/data.py:89)).

### 6.3 Training / eval

- Batch size: **32** (train, val, test; `DataLoader` from
  `torch_geometric.loader`).
- Shuffle: `True` (train), `False` (val, test). `num_workers=0`.
- Loss: MSE on normalised target.
- Training monitor: per-epoch mean training loss, validation MAE,
  and test MAE at the current best-validation epoch. Metrics are
  printed every `log_every=10` epochs (and always on the final epoch).
- Default number of epochs: **100**
  (`run_qm9.py --epochs` default). Report experiments use this value.
- Validation metric: MAE on the denormalised prediction -
  `eval_epoch` receives `denorm_std=std` and multiplies the residual
  by `std` in the `mae` helper so numbers are reported in the original
  physical units (Debye for dipole moment mu, target 0).
- Test metric: same MAE in physical units, computed at the best-val
  epoch.

### 6.4 Result logging

- `run_experiment` returns a dict with `best_val`, `test_at_best`,
  `history` (per-epoch `(epoch, train_loss, val, test@best)`),
  `n_params`, and `best_state`.
- `run_qm9.py` appends a single row per invocation to
  `results_qm9.csv` with columns:
  `config, seed, target, epochs, best_val_mae, test_mae, n_params`.

### 6.5 CLI

```bash
cd src
uv run python run_qm9.py --config body_4_parity_on --seed 0 --epochs 100
```

Flags (from [src/run_qm9.py](src/run_qm9.py)):
- `--config {body_2_parity_off, body_4_parity_on, body_4_parity_off,
   body_n_parity_off, body_n_parity_on}` (required).
- `--seed` (default 0).
- `--epochs` (default 100).
- `--target` (default 0 = dipole moment mu).
- `--batch-size` (default 32).
- `--root` (default `data/QM9`).
- `--results-csv` (default `results_qm9.csv`).
- `--cpu` (force CPU device).

## 7. Task 2 + 3: ChIRo R/S classification and docking ranking

Driver: [src/run_chiro.py](src/run_chiro.py), data loaders in
[src/data.py:293](src/data.py:293) and
[src/data.py:317](src/data.py:317).

### 7.1 Dataset provenance

The Adams et al. (2022) pickled splits must be placed directly in
`src/data/ChiRo/` (see filenames hard-coded in
[src/data.py:280](src/data.py:280) and
[src/data.py:286](src/data.py:286)):

- R/S splits:
  - `train_RS_classification_enantiomers_MOL_326865_55084_27542.pkl`
  - `validation_RS_classification_enantiomers_MOL_70099_11748_5874.pkl`
  - `test_RS_classification_enantiomers_MOL_69719_11680_5840.pkl`
- Docking splits:
  - `train_small_enantiomers_stable_full_screen_docking_MOL_margin3_234622_48384_24192.pkl`
  - `validation_small_enantiomers_stable_full_screen_docking_MOL_margin3_49878_10368_5184.pkl`
  - `test_small_enantiomers_stable_full_screen_docking_MOL_margin3_50571_10368_5184.pkl`

Each pickle is a pandas DataFrame with at least:
`rdkit_mol_cistrans_stereo` (RDKit `Mol` with one conformer attached),
`ID` (unique stereoisomer ID), `SMILES_nostereo` (pair identifier),
and the task target column (`RS_label_binary` or `top_score`).

Optical-rotation data is **not** included; it must be extracted from
Reaxys per the appendix of Adams et al. (2022). The docking ranking
task replaces it and uses only publicly redistributable data.

### 7.2 Featurisation

Featurisation is intentionally simpler than ChIRo's 52-dim atom / 14-dim
bond encoding, because experiments compare only our five conditions
against each other (not against ChIRo's numbers):

- **Node features** (11-dim, `in_dim=11`): atomic-number one-hot over
  `[C, H, N, O, F, P, S, Cl, Br, I, Other]`
  ([src/data.py:125](src/data.py:125)). Unknown elements drop into the
  last slot.
- **Edge features** (4-dim, `edge_dim=4`): bond-type one-hot over
  `[SINGLE, DOUBLE, TRIPLE, AROMATIC]`
  ([src/data.py:127](src/data.py:127)). Edges are emitted in both
  directions; empty-edge molecules produce empty `edge_index` and
  `edge_attr`.
- **Positions:** taken from `mol.GetConformer(0)`.
- **`chi`:** precomputed via `compute_cip_order_from_mol(mol)` +
  `signed_volume_per_atom`. In the ChIRo path we assume PyG node
  indices == RDKit atom indices (we built the Data from the mol).
- **Pair / stereo metadata:** `data.pair_id` (integer index over
  unique `SMILES_nostereo`) and `data.stereo_id` in `{0, 1}` (first
  vs. second stereoisomer ID encountered within that pair). Required
  for the ranking evaluator; harmless but carried through for R/S too.

All three splits are cached as `torch.save` lists of `Data` objects
under `src/data/ChiRo/processed/{rs, docking}/` keyed by target column
(see `_process_chiro_split` in [src/data.py:176](src/data.py:176)).
Re-runs deserialise instantly.

### 7.3 Subsampling

- Controlled by `--max-per-split` (default **5000**; pass `-1` for all).
- For R/S (`target_col="RS_label_binary"`, `pair_subsample=False`):
  rows are i.i.d. sampled via `df.sample(n=max_rows,
  random_state=seed)`.
- For docking (`pair_subsample=True`): sampling is at the
  `SMILES_nostereo` (enantiomer-pair) level. We compute the average
  rows-per-pair in the split, pick the number of **pairs** needed to
  hit roughly `max_rows` rows, and filter the DataFrame to rows
  belonging to that subset. This guarantees both enantiomers of every
  retained pair survive, which is required for the ranking metric.
  The shuffle uses `numpy.random.default_rng(seed)`.
- The same `seed` threads all random operations (split subsample,
  RNG in `seed_everything`, and the data-split permutation).

### 7.4 R/S classification

- **Task setting:** binary classification, target = `RS_label_binary`
  (0/1). No normalisation is applied (`normalise=False`);
  `mean, std = 0.0, 1.0` are returned only for signature parity with
  QM9.
- **Loss:** `binary_cross_entropy_with_logits` on the raw output
  (head produces a single logit).
- **Validation metric** (used for model selection): **ROC-AUC** on
  `sigmoid(logit)` vs. binary label, via
  `sklearn.metrics.roc_auc_score`.
- **Test metrics at best checkpoint:** ROC-AUC (`test_auc`) and
  threshold-0 accuracy (`test_acc`), both recomputed in
  [src/run_chiro.py:77](src/run_chiro.py:77) after reloading
  `best_state`.
- **Epochs:** default 50 (`--epochs`).
- **Batch size:** 32 (default).
- **Scheduler:** `ReduceLROnPlateau(mode="max", factor=0.9, patience=5)`
  on val ROC-AUC.

### 7.5 Docking ranking

- **Task setting:** regression on z-scored `top_score`, evaluated as
  pairwise ranking accuracy.
- **Target normalisation:** z-score with train-split mean/std
  ([src/data.py:262](src/data.py:262)); applied in-place to
  `d.y` for every `Data` across all three splits. The returned
  `(mean, std)` is printed to stdout but **not** used to denormalise
  during evaluation (ranking accuracy is scale- and shift-invariant).
- **Loss:** MSE on the z-scored target.
- **Validation / test metric:**
  [`ranking_accuracy`](src/train.py:51):
  1. Run the model over the loader and collect `pred`, `true`, `pair_id`,
     `stereo_id` for every sample.
  2. For each `(pair_id, stereo_id)` pair, accumulate prediction / true
     sums and counts across all conformers of that stereoisomer.
  3. Average predictions and truths per stereoisomer.
  4. Iterate over pair IDs. If both members `(pid, 0)` and `(pid, 1)`
     are present, compute `pred_diff = pred_0 - pred_1` and
     `true_diff = true_0 - true_1`. Count as correct iff
     `pred_diff * true_diff > 0` (strict same-sign). **Exact ties in
     either prediction or truth count as incorrect** (conservative
     convention).
  5. Return `correct / max(total, 1)`.
  Pairs with exactly one member surviving subsampling are skipped.
  A parity-insensitive model produces identical predictions for
  enantiomer pairs (identical distance graph), so every pair is a tie
  and accuracy collapses to 0.5 once ties are broken randomly - but
  **our convention scores ties as incorrect**, so the floor can be
  below 0.5 in the reported numbers.
- **Selection direction:** higher is better (`better = new > best`).
- **Epochs:** default 50.

### 7.6 Result logging

`run_chiro.py` appends one row per invocation to `results_chiro.csv`
with columns:
`task, config, seed, epochs, max_per_split, best_val, test_at_best,
[test_acc, test_auc for rs only,] n_params`.

### 7.7 CLI

```bash
cd src
uv run python run_chiro.py --task rs      --config body_4_parity_on --seed 0 --epochs 50
uv run python run_chiro.py --task docking --config body_n_parity_on --seed 0 --epochs 50
```

Flags (from [src/run_chiro.py](src/run_chiro.py)):
- `--task {rs, docking}` (required).
- `--config <one of MODEL_CONFIGS>` (required).
- `--seed` (default 0).
- `--epochs` (default 50).
- `--batch-size` (default 32).
- `--max-per-split` (default 5000; `-1` for all).
- `--root` (default `data/ChiRo`).
- `--results-csv` (default `results_chiro.csv`).
- `--cpu`.

## 8. Invariance sanity tests

[src/test_features.py](src/test_features.py) is the regression gate on
the geometric primitives. It is runnable as either
`uv run pytest test_features.py` or `uv run python test_features.py`.

Four tests (all must pass before training):

1. `test_signed_volume_rotation_preserves` - a uniformly random SO(3)
   matrix (QR of a Gaussian with sign fix) leaves `chi` unchanged to
   `1e-4` (SO(3)-invariance).
2. `test_signed_volume_reflection_flips_sign` - reflection through the
   xy-plane flips `chi` to its negative to `1e-5`
   (parity-sensitive pseudoscalar).
3. `test_lrf_8frame_is_E3_invariant` - for a 5-atom toy molecule, the
   row-sorted set of per-frame projections of neighbour vectors onto
   the LRF at atom 0 is invariant under both rotation and reflection
   to `1e-4` when using all 8 sign-flip frames.
4. `test_lrf_4frame_breaks_under_reflection` - with only the 4
   right-handed frames, rotation invariance still holds but
   reflection **must** change the projection set (otherwise the
   4-frame LRF would be O(3)-invariant and chirality-blind).

The "canonical" projection comparison round-sorts each frame's
projections lex-order to remove ordering ambiguity introduced by the
eigendecomposition's tiny numerical noise (see comments in
[src/test_features.py:92](src/test_features.py:92)).

## 9. Exact hyperparameter summary

| item                          | value                                          |
|-------------------------------|------------------------------------------------|
| `emb_dim`                     | 64                                             |
| `num_layers`                  | 4                                              |
| `in_dim` (node feat dim)      | 11                                             |
| `edge_dim` (edge feat dim)    | 4                                              |
| `out_dim` (head)              | 1                                              |
| Batch size                    | 32                                             |
| Optimiser                     | Adam, `lr=1e-3`                                |
| LR scheduler                  | `ReduceLROnPlateau(factor=0.9, patience=5, min_lr=1e-5)` |
| Weight decay / dropout        | none                                           |
| Aggregation                   | `add`                                          |
| Pooling                       | `global_mean_pool`                             |
| Activation                    | `ReLU` (with `BatchNorm1d` before)             |
| Residual connection           | `h + conv(h, ...)` per layer                   |
| QM9 train/val/test            | 1000/1000/1000 molecules, `torch.randperm` w/ `Generator(seed)` |
| QM9 target                    | column 0 = dipole moment mu (changeable via `--target`) |
| QM9 target normalisation      | z-score from **train-only** mean/std           |
| QM9 epochs                    | 100                                            |
| ChIRo subsample default       | 5000 per split (pairs for docking)             |
| ChIRo epochs                  | 50                                             |
| ChIRo R/S target              | `RS_label_binary`, no normalisation            |
| ChIRo docking target          | `top_score`, z-scored on train                 |
| `eig_tol` (LRF validity)      | `1e-6`                                         |
| CIP proxy                     | `Chem.CanonicalRankAtoms(mol, breakTies=False)` after `AssignStereochemistry(cleanIt=True, force=True)` |

## 10. Command summary

```bash
# Setup
cd src
uv python pin 3.11
uv sync

# Invariance regression gate
uv run pytest test_features.py
# (or: uv run python test_features.py)

# QM9: sweep all five configs on one seed
for cfg in body_2_parity_off body_4_parity_on body_4_parity_off body_n_parity_off body_n_parity_on; do
  uv run python run_qm9.py --config "$cfg" --seed 0
done

# ChIRo R/S and docking (5000 rows/pairs per split, one seed, 50 epochs)
for cfg in body_2_parity_off body_4_parity_on body_4_parity_off body_n_parity_off body_n_parity_on; do
  uv run python run_chiro.py --task rs       --config "$cfg" --seed 0 --epochs 50
  uv run python run_chiro.py --task docking  --config "$cfg" --seed 0 --epochs 50
done
```

Multi-seed runs simply sweep `--seed` over `{0, 1, 2, ...}`; every
seed produces a deterministic 1k/1k/1k QM9 split and a deterministic
ChIRo subsample, so each row in `results_*.csv` is a single
(config, seed) pair.
