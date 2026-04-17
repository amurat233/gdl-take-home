"""Dataset loaders and transforms.

  - SetTarget:      pick one scalar column out of QM9's 19-dim data.y.
  - PrecomputeChi:  run compute_cip_order + signed_volume_per_atom once per
                    sample and store as `data.chi` (N, 1). Storing at the node
                    level makes PyG batching trivial; cip_idx never leaves
                    the transform so we avoid manual node-index offsetting.
  - load_qm9_split: 1k/1k/1k QM9 subset, covalent graph (no CompleteGraph),
                    z-score normalised target.
  - ChIRo loaders are stubbed (NotImplementedError) until the dataset is in
    hand.
"""
from __future__ import annotations

from pathlib import Path

import torch
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import BaseTransform, Compose

from features import compute_cip_order, signed_volume_per_atom


class SetTarget(BaseTransform):
    """Select a single scalar target column from data.y."""

    def __init__(self, target_idx: int = 0):
        self.target_idx = target_idx

    def forward(self, data: Data) -> Data:
        data.y = data.y[:, self.target_idx]
        return data


class PrecomputeChi(BaseTransform):
    """Attach per-atom signed volume chi = (N, 1) to the Data object.

    Zero everywhere CIP cannot rank the top-3 neighbours strictly (or atoms
    with <3 bonded neighbours).
    """

    def forward(self, data: Data) -> Data:
        cip_idx, mask = compute_cip_order(data)
        data.chi = signed_volume_per_atom(data.pos, cip_idx, mask).to(data.pos.dtype)
        return data


def load_qm9_split(
    root: str | Path = "data/QM9",
    target_idx: int = 0,
    train_size: int = 1000,
    val_size: int = 1000,
    test_size: int = 1000,
    batch_size: int = 32,
    seed: int = 0,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, float, float]:
    """Load a 1k/1k/1k QM9 subset with z-score normalised target.

    Covalent-only graph: QM9 ships with covalent edges (no CompleteGraph
    transform applied, matching report Section 4.1).

    Returns:
        train_loader, val_loader, test_loader, mean, std.
    """
    root = str(Path(root).expanduser())
    transform = Compose([SetTarget(target_idx), PrecomputeChi()])
    dataset = QM9(root=root, transform=transform)

    # Deterministic permutation.
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(dataset), generator=g)
    train_idx = perm[:train_size]
    val_idx = perm[train_size : train_size + val_size]
    test_idx = perm[train_size + val_size : train_size + val_size + test_size]

    train_ds = dataset[train_idx]
    val_ds = dataset[val_idx]
    test_ds = dataset[test_idx]

    # Z-score normalisation computed on the training split only.
    ys = torch.stack([data.y for data in train_ds]).view(-1)
    mean = float(ys.mean().item())
    std = float(ys.std().item())

    class Normalise(BaseTransform):
        def forward(self, data: Data) -> Data:
            data.y = (data.y - mean) / std
            return data

    norm = Normalise()
    train_ds.transform = Compose([transform, norm])  # type: ignore[attr-defined]
    val_ds.transform = Compose([transform, norm])    # type: ignore[attr-defined]
    test_ds.transform = Compose([transform, norm])   # type: ignore[attr-defined]

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, mean, std


# ---------------------------------------------------------------------------
# ChIRo loaders
# ---------------------------------------------------------------------------
#
# The Adams et al. (2022) splits ship as pandas DataFrames pickled with an
# `rdkit_mol_cistrans_stereo` column (mol object + 1 conformer) and a task
# target. We convert each row to a PyG Data and precompute chi.
#
# Node features (11-dim to match the MPNN default in_dim): atomic-number
# one-hot over the ChIRo atom set [C, H, N, O, F, P, S, Cl, Br, I, Other].
# This is intentionally simpler than ChIRo's 52-dim encoding (per the
# project brief, we aren't comparing against ChIRo directly).
# Edge features (4-dim to match the existing edge_dim=4): bond-type one-hot
# over [SINGLE, DOUBLE, TRIPLE, AROMATIC].

import pickle

from features import compute_cip_order_from_mol, signed_volume_per_atom

_CHIRO_ATOMS = ["C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
_CHIRO_BONDS = [
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
]


def _mol_to_data(mol, y: torch.Tensor) -> Data | None:
    """Build a PyG Data from an RDKit mol with a conformer + precompute chi."""
    N = mol.GetNumAtoms()
    if N == 0 or mol.GetNumConformers() == 0:
        return None

    x = torch.zeros(N, 11)
    for i, a in enumerate(mol.GetAtoms()):
        sym = a.GetSymbol()
        idx = _CHIRO_ATOMS.index(sym) if sym in _CHIRO_ATOMS else 10
        x[i, idx] = 1.0

    conf = mol.GetConformer(0)
    pos = torch.empty(N, 3)
    for i in range(N):
        p = conf.GetAtomPosition(i)
        pos[i, 0], pos[i, 1], pos[i, 2] = p.x, p.y, p.z

    edges: list[list[int]] = []
    eattrs: list[list[float]] = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        b = _CHIRO_BONDS.index(bt) if bt in _CHIRO_BONDS else 0
        attr = [0.0] * 4
        attr[b] = 1.0
        edges.append([u, v]); eattrs.append(attr)
        edges.append([v, u]); eattrs.append(attr)

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(eattrs, dtype=torch.float32)
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_attr = torch.zeros(0, 4)

    data = Data(x=x, pos=pos, edge_index=edge_index, edge_attr=edge_attr, y=y)
    cip_idx, mask = compute_cip_order_from_mol(mol)
    data.chi = signed_volume_per_atom(pos, cip_idx, mask).to(pos.dtype)
    return data


def _process_chiro_split(
    pickle_path: Path,
    target_col: str,
    cache_path: Path,
    max_rows: int | None,
    seed: int,
    pair_subsample: bool = False,
) -> list[Data]:
    """Load a ChIRo pickle split, convert to PyG Data list, cache to disk.

    Subsampling is deterministic (seeded). When pair_subsample=True (docking),
    we sample at the SMILES_nostereo (enantiomer-pair) level so that both
    enantiomers of every retained pair survive — required for ranking
    evaluation. Otherwise rows are sampled i.i.d.

    Each Data also carries pair_id (per unique SMILES_nostereo) and
    stereo_id (0 or 1 within a pair, based on the order the two stereo IDs
    appear in the split), enabling ranking-accuracy evaluation.
    """
    if cache_path.exists():
        return torch.load(cache_path, weights_only=False)

    with pickle_path.open("rb") as f:
        df = pickle.load(f)

    if pair_subsample and max_rows is not None and len(df) > max_rows:
        n_unique = df["SMILES_nostereo"].nunique()
        avg = len(df) / n_unique
        n_keep = max(1, int(round(max_rows / avg)))
        import numpy as np
        rng = np.random.default_rng(seed)
        nostereos = df["SMILES_nostereo"].unique()
        rng.shuffle(nostereos)
        keep = set(nostereos[:n_keep])
        df = df[df["SMILES_nostereo"].isin(keep)].reset_index(drop=True)
    elif (not pair_subsample) and max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    pair_ids = {s: i for i, s in enumerate(df["SMILES_nostereo"].unique())}
    stereo_map: dict[str, int] = {}
    for nostereo, g in df.groupby("SMILES_nostereo", sort=False):
        for i, idv in enumerate(g["ID"].unique()[:2]):
            stereo_map[idv] = i

    out: list[Data] = []
    for _, row in df.iterrows():
        if row["ID"] not in stereo_map:
            continue
        mol = row["rdkit_mol_cistrans_stereo"]
        y = torch.tensor([float(row[target_col])], dtype=torch.float32)
        d = _mol_to_data(mol, y)
        if d is None:
            continue
        d.pair_id = torch.tensor([pair_ids[row["SMILES_nostereo"]]], dtype=torch.long)
        d.stereo_id = torch.tensor([stereo_map[row["ID"]]], dtype=torch.long)
        out.append(d)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache_path)
    return out


def _chiro_loaders(
    splits: dict[str, Path],
    target_col: str,
    cache_dir: Path,
    batch_size: int,
    max_per_split: int | None,
    seed: int,
    num_workers: int,
    normalise: bool,
) -> tuple[DataLoader, DataLoader, DataLoader, float, float]:
    pair_sub = target_col == "top_score"
    train_ds = _process_chiro_split(
        splits["train"], target_col, cache_dir / f"train_{target_col}.pt",
        max_per_split, seed, pair_subsample=pair_sub,
    )
    val_ds = _process_chiro_split(
        splits["val"], target_col, cache_dir / f"val_{target_col}.pt",
        max_per_split, seed, pair_subsample=pair_sub,
    )
    test_ds = _process_chiro_split(
        splits["test"], target_col, cache_dir / f"test_{target_col}.pt",
        max_per_split, seed, pair_subsample=pair_sub,
    )

    mean, std = 0.0, 1.0
    if normalise:
        ys = torch.cat([d.y for d in train_ds]).view(-1)
        mean = float(ys.mean().item())
        std = float(ys.std().item()) or 1.0
        for ds in (train_ds, val_ds, test_ds):
            for d in ds:
                d.y = (d.y - mean) / std

    for d in train_ds + val_ds + test_ds:
        d.y = d.y.view(-1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, mean, std


_RS_FILES = {
    "train": "train_RS_classification_enantiomers_MOL_326865_55084_27542.pkl",
    "val":   "validation_RS_classification_enantiomers_MOL_70099_11748_5874.pkl",
    "test":  "test_RS_classification_enantiomers_MOL_69719_11680_5840.pkl",
}

_DOCK_FILES = {
    "train": "train_small_enantiomers_stable_full_screen_docking_MOL_margin3_234622_48384_24192.pkl",
    "val":   "validation_small_enantiomers_stable_full_screen_docking_MOL_margin3_49878_10368_5184.pkl",
    "test":  "test_small_enantiomers_stable_full_screen_docking_MOL_margin3_50571_10368_5184.pkl",
}


def load_chiro_rs(
    root: str | Path = "data/ChiRo",
    batch_size: int = 32,
    max_per_split: int | None = 5000,
    seed: int = 0,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, float, float]:
    """R/S binary classification on ChIRo enantiomer split.

    Target = `RS_label_binary` (0 / 1). mean/std returned for signature
    parity with load_qm9_split; no normalisation applied (mean=0, std=1).
    Default `max_per_split=5000` subsamples the (very large) splits for
    tractable runs; pass None to use all available rows.
    """
    root = Path(root).expanduser()
    splits = {k: root / v for k, v in _RS_FILES.items()}
    cache = root / "processed" / "rs"
    return _chiro_loaders(
        splits, target_col="RS_label_binary", cache_dir=cache,
        batch_size=batch_size, max_per_split=max_per_split, seed=seed,
        num_workers=num_workers, normalise=False,
    )


def load_chiro_docking(
    root: str | Path = "data/ChiRo",
    batch_size: int = 32,
    max_per_split: int | None = 5000,
    seed: int = 0,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, float, float]:
    """Enantiomer docking-score regression on ChIRo small-screen split.

    Target = `top_score` (docking score, float). Z-score normalised using
    train-split statistics; returned (mean, std) lets the trainer
    de-normalise MAE back into the original docking-score units.
    """
    root = Path(root).expanduser()
    splits = {k: root / v for k, v in _DOCK_FILES.items()}
    cache = root / "processed" / "docking"
    return _chiro_loaders(
        splits, target_col="top_score", cache_dir=cache,
        batch_size=batch_size, max_per_split=max_per_split, seed=seed,
        num_workers=num_workers, normalise=True,
    )
