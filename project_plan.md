# Scaffolding Plan: Parity-Sensitive Geometric GNN Project (simplified)

## Context

Theory/methodology is already written (`report.md`, `project_plan.md`). The thesis: chirality sensitivity in geometric GNNs is governed by **parity** (behaviour under reflection), not body order. Five feature levels compared on a shared `InvariantMPNNLayer`-style backbone:

- **L1 (2-body, parity-insensitive):** distance only
- **L2 (4-body, parity-sensitive):** distance + signed tetrahedral volume `χ_i, χ_j` (CIP-ordered)
- **L2' (4-body, parity-insensitive):** distance + `|χ_i|, |χ_j|`
- **L3a (n-body, parity-insensitive):** covariance-LRF frame-averaged over all 8 sign-flip frames
- **L3b (n-body, parity-sensitive):** same, restricted to 4 right-handed frames

Experiments: QM9 dipole moment (1k/1k/1k), ChIRo R/S, optional ChIRo optical rotation.

**Design goal:** stay close to practical_4's single-notebook shape. A handful of flat `.py` modules, functions-first, classes only where PyG demands them (MessagePassing subclasses). No package hierarchy, no configs folder, no experiments folder, no separate metrics/logging modules. Not meant to be extended or reused after this project.

**Confirmed decisions:** Python 3.11 · covalent-only QM9 graph · CIP via `Chem.CanonicalRankAtoms` proxy · ChIRo loader stubbed · `uv` for deps · MacBook MPS supported.

---

## Directory layout

```
src/
├── pyproject.toml           # uv-managed deps
├── .python-version          # 3.11
├── README.md                # short usage guide (overwrite the empty one)
├── device.py                # get_device, eigh_safe, seed_everything
├── features.py              # all geometric feature computation
├── models.py                # MessagePassing layers + MPNNModel backbone
├── data.py                  # QM9 loader + transforms; ChIRo stub
├── train.py                 # train/eval loops, metrics, run_experiment, LEVEL_CONFIGS
├── run_qm9.py               # top-level script (argparse → train.run_experiment)
├── run_chiro.py             # top-level script (R/S + optical-rotation via --task)
└── test_features.py         # 3 invariance sanity asserts, runnable via pytest or directly
```

That's **9 files**, flat, no nested packages. Scripts import siblings directly (`from features import signed_volume_per_atom`). CWD = `src/` when run via `uv run`.

Drops from the previous plan: `utils/`, `features/`, `models/`, `data/`, `training/`, `experiments/`, `scripts/`, `tests/`, `configs.py`, `metrics.py`, `logging.py`, three separate experiment orchestrators, and `__init__.py` plumbing. None of them earn their keep for a once-off project.

---

## What gets implemented now vs left as TODO

### `device.py` — fully implemented (tiny)

```python
def get_device(prefer_mps: bool = True) -> torch.device:
    # MPS > CUDA > CPU
def eigh_safe(mat: torch.Tensor) -> tuple[Tensor, Tensor]:
    # Always route to CPU (MPS linalg.eigh has gaps on small 3x3 batches)
    # Use detach() — we don't backprop through eigendecomp
def seed_everything(seed: int) -> None:
    # random, numpy, torch.manual_seed, cuda, mps
```

### `features.py` — fully implemented (this is where the real thinking lives)

```python
# --- distances ---
def pairwise_distance(pos, edge_index) -> Tensor:       # (E, 1)

# --- signed volume with CIP ordering ---
def compute_cip_order(data) -> tuple[Tensor, Tensor]:
    """(cip_idx [N,3] int64, mask [N] bool).
    Uses Chem.AssignStereochemistry + Chem.CanonicalRankAtoms(mol, breakTies=False).
    mask[i]=True iff >=3 bond neighbours AND top-3 ranks are strictly ordered.
    Uses a small to_rdkit(data) helper ported from practical_4."""

def signed_volume_per_atom(pos, cip_idx, mask) -> Tensor:
    """(N, 1). chi = v1 · (v2 × v3) where v_k = pos[cip_idx[:,k]] - pos.
    Zero where !mask. Pure torch, vectorised, differentiable."""

# --- covariance LRF frames ---
SIGN_FLIP_SIGNS: Tensor          # (8, 3) constant
RIGHT_HANDED_MASK: Tensor        # (8,) bool, prod==+1

def covariance_per_atom(pos, edge_index) -> Tensor:     # (N, 3, 3)
    # r_ij = pos[dst] - pos[src]; outer = r_ij ⊗ r_ij
    # cov = scatter(outer, src, dim=0, dim_size=N, reduce='mean')

def lrf_frames(cov, parity_sensitive, eig_tol=1e-6) -> tuple[Tensor, Tensor]:
    # 1. eigh_safe → eigvals ascending → resort descending
    # 2. Force det(E)=+1 by flipping column 3 where det<0
    #    (so right-handed subset = {signs : prod==+1}, a clean 4-frame slice)
    # 3. frame_valid = min pairwise eigenvalue gap > eig_tol
    # 4. signs = 8 rows or 4 rows based on parity_sensitive
    # 5. frames = eigvecs[:,None] * signs[None,:,None,:]  → (N, K, 3, 3)
```

**Why these are not stubbed:**
- `signed_volume_per_atom` and `lrf_frames` are the theoretical contribution. Silent bugs here invalidate the whole experiment. Also, `test_features.py` tests them directly, so they must exist.
- CIP ordering has subtle ambiguity handling (the `mask`) that needs careful implementation; TODO-ing it would block L2.
- Forcing `det(E)=+1` up front is the clean trick that makes `RIGHT_HANDED_MASK = signs.prod()==+1`. Worth getting right once.

**Batching gotcha (documented in code comment):** `chi` is precomputed once per sample in `PrecomputeChi` and stored as `data.chi` (plain node-level `(N,1)` tensor — PyG batches trivially). `cip_idx` never leaves the transform, sidestepping the PyG node-index offset issue.

### `models.py` — fully implemented

Three MessagePassing layer classes + one backbone wrapper:

```python
class DistanceLayer(MessagePassing):
    """Port of practical_4 InvariantMPNNLayer. mlp_msg dim = 2*d + 1 + edge_dim."""
    def layer_inputs(self, data): return dict(pos=data.pos, edge_index=data.edge_index, edge_attr=data.edge_attr)

class SignedVolumeLayer(MessagePassing):
    """parity_sensitive toggle. mlp_msg dim = 2*d + 3 + edge_dim (dist, chi_i, chi_j)."""
    def __init__(self, emb_dim, edge_dim, parity_sensitive: bool, aggr='add'): ...
    def layer_inputs(self, data):
        chi = data.chi if self.parity_sensitive else data.chi.abs()
        return dict(pos=data.pos, chi=chi, edge_index=data.edge_index, edge_attr=data.edge_attr)

class LRFLayer(MessagePassing):
    """parity_sensitive toggle (4 vs 8 frames). mlp_msg dim = 2*d + 1 + 3 + edge_dim.
    Recomputes frames every forward (per report §3.5)."""
    def layer_inputs(self, data):
        cov = covariance_per_atom(data.pos, data.edge_index)
        frames, fvalid = lrf_frames(cov, self.parity_sensitive)
        return dict(pos=data.pos, frames=frames, frame_valid=fvalid,
                    edge_index=data.edge_index, edge_attr=data.edge_attr)

class MPNNModel(Module):
    """lin_in → [residual conv]*L → global_mean_pool → lin_pred. Uses conv.layer_inputs(data)
    so backbone is layer-agnostic (no isinstance branching)."""
```

**Key implementation in `LRFLayer.message`** (the only tricky forward):
```python
def message(self, h_i, h_j, pos_i, pos_j, frames_i, frame_valid_i, edge_attr):
    r_ij = pos_j - pos_i
    dist = r_ij.norm(dim=-1, keepdim=True)                       # (E, 1)
    # Frames have columns = eigvecs, so (g^T r)_a = eigvec_a · r:
    proj = torch.einsum('ekra,er->eka', frames_i, r_ij)           # (E, K, 3)
    proj = proj * frame_valid_i.view(-1, 1, 1).float()            # fallback to 0 for degenerate

    # Stack K frame-copies along batch dim, single MLP call, reshape + mean
    E, K = proj.shape[:2]
    def rep(x): return x.unsqueeze(1).expand(-1, K, -1).reshape(E*K, -1)
    msg_in = torch.cat([rep(h_i), rep(h_j), rep(dist), proj.reshape(E*K, 3), rep(edge_attr)], dim=-1)
    return self.mlp_msg(msg_in).view(E, K, -1).mean(dim=1)        # (E, d)
```

PyG's `propagate` auto-slices kwargs named `foo` into `foo_i`/`foo_j` when the tensor's dim-0 equals N. So `frames` and `frame_valid` are passed as kwargs; only `frames_i`/`frame_valid_i` are consumed in `message`.

### `data.py` — QM9 implemented, ChIRo stubbed

```python
class SetTarget(BaseTransform): ...         # port from practical_4
class PrecomputeChi(BaseTransform):         # calls compute_cip_order + signed_volume_per_atom
    def __call__(self, data):
        cip_idx, mask = compute_cip_order(data)
        data.chi = signed_volume_per_atom(data.pos, cip_idx, mask)   # (N, 1)
        return data

def load_qm9_split(root, target_idx=0, train_size=1000, val_size=1000, test_size=1000, seed=0):
    # transforms = SetTarget(target_idx) + PrecomputeChi()  — no CompleteGraph (covalent per report §4.1)
    # z-score normalise targets; return (train_loader, val_loader, test_loader, mean, std)

def load_chiro_rs(...):       raise NotImplementedError("See keiradams/ChIRo; dataset not yet in hand.")
def load_chiro_optrot(...):   raise NotImplementedError
```

### `train.py` — real structure, train/eval bodies written (small), runner skeletal

```python
# --- metrics (tiny, inline) ---
def mae(pred, true, std=None): ...
def accuracy(logits, y): ...
def roc_auc(probs, y): ...                  # sklearn.metrics.roc_auc_score
def sign_accuracy(pred, true): ...

# --- loops (real bodies, ~8 lines each, ported from practical_4) ---
def train_epoch(model, loader, optimizer, loss_fn, device) -> float: ...
def eval_epoch(model, loader, metric_fn, device, denorm_std=None) -> float: ...

# --- runner (skeletal — TODO bodies but real outline) ---
def run_experiment(level: str, loaders, *, task: str, n_epochs: int, seed: int, device) -> dict:
    """Seed → build MPNNModel with layer_cls from LEVEL_CONFIGS → Adam 1e-3 →
    ReduceLROnPlateau(0.9, 5, 1e-5) → best-val checkpoint → return
    {best_val, test_at_best, history}. Body left as TODO; structure is 20-30 lines."""

# --- configs (just data) ---
LEVEL_CONFIGS = {
    "L1_dist":        dict(layer_cls=DistanceLayer,     layer_kwargs={}),
    "L2_chi":         dict(layer_cls=SignedVolumeLayer, layer_kwargs={"parity_sensitive": True}),
    "L2_abs_chi":     dict(layer_cls=SignedVolumeLayer, layer_kwargs={"parity_sensitive": False}),
    "L3a_lrf_all":    dict(layer_cls=LRFLayer,          layer_kwargs={"parity_sensitive": False}),
    "L3b_lrf_chiral": dict(layer_cls=LRFLayer,          layer_kwargs={"parity_sensitive": True}),
}
```

### `run_qm9.py` — skeletal (30 lines)

```python
# argparse: --level, --seed, --epochs (default 100), --target (default 0)
# load_qm9_split → run_experiment(task="regression") → print + maybe append to results.csv
```

### `run_chiro.py` — skeletal (~40 lines)

```python
# argparse: --level, --seed, --task {"rs","optrot"}, --epochs (default 50)
# dispatch to load_chiro_rs or load_chiro_optrot → run_experiment → print
```

### `test_features.py` — fully implemented (3 asserts)

```python
def test_signed_volume_reflection_flips_sign(): ...   # sample 4 points, reflect z, chi → -chi
def test_signed_volume_rotation_preserves(): ...      # random SO(3) Q, chi unchanged
def test_lrf_invariance(): ...                        # 8-frame E(3)-invariant; 4-frame SO(3) but not E(3)
# Runnable: `uv run pytest test_features.py` or `uv run python test_features.py`
```

---

## `pyproject.toml`

```toml
[project]
name = "gdl-parity"
version = "0.1.0"
description = "Parity, not just body order: a feature hierarchy for chirality-sensitive GNNs"
requires-python = ">=3.11,<3.12"
dependencies = [
    "torch>=2.5,<2.8",
    "torch-geometric>=2.6",
    "numpy>=1.26,<2.2",
    "scipy>=1.13",
    "rdkit>=2024.9",
    "scikit-learn>=1.5",
    "tqdm>=4.66",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]
```

**Notes:**
- Drop `torch-scatter` entirely — `from torch_geometric.utils import scatter` (PyG ≥2.5) is a drop-in replacement and avoids the #1 install pain point on macOS.
- No `[build-system]`, no `[project.scripts]`, no hatch config — this isn't a distributable package.
- `.python-version` → `3.11`.

### `uv` commands

```bash
cd src
uv python pin 3.11
uv sync
uv run python run_qm9.py --level L1_dist --seed 0
uv run python run_chiro.py --level L3b_lrf_chiral --seed 0 --task rs
uv run pytest test_features.py
```

---

## Reused from practical_4

Direct ports (same shape, minimal edits):
- `InvariantMPNNLayer` → `DistanceLayer` (add `layer_inputs`).
- `MPNNModel` backbone (lin_in → residual convs → global_mean_pool → lin_pred).
- `SetTarget` transform.
- `to_rdkit(data)` helper (used inside `compute_cip_order`).
- `train()` / `eval()` loop bodies.
- `rot_trans_invariance_unit_test` pattern → adapted per-level in `test_features.py`.

---

## Verification

1. `cd src && uv sync` — completes without wheel errors on Python 3.11.
2. `uv run python -c "from device import get_device; print(get_device())"` — prints `mps` on the MacBook.
3. `uv run pytest test_features.py` — all three sanity checks pass:
   - Signed volume: reflection flips sign, rotation preserves.
   - LRF 8-frame: E(3)-invariant (rotation + reflection both preserve).
   - LRF 4-frame: SO(3)-invariant but NOT E(3)-invariant (reflection must change the output).
4. `uv run python run_qm9.py --level L1_dist --seed 0 --epochs 2` — at minimum, loads data, builds model, runs 2 epochs without crash. Final result formatting may be TODO.
5. Import smoke test: `uv run python -c "import models, features, data, train; print('ok')"`.

## Caveats

- CIP via `CanonicalRankAtoms(breakTies=False)` is a standard proxy used by MolKGNN/ChIRo; full CIP-2013 is out of scope. Document in report §6.2 Limitations.
- `chi` precomputed once per sample — if you later want to train on reflected molecules to empirically verify parity, the `PrecomputeChi` transform must re-run after any position transform.
- Eigendecomp is detached in `eigh_safe` (matches Frame Averaging's treatment). Remove `.detach()` if gradients through eigenvalues become desirable.
- ChIRo loaders stay as `NotImplementedError` until you obtain the dataset.