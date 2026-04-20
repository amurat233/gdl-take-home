"""Dataset loaders, transforms, and prepared-file writers."""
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
    def __init__(self, target_idx: int = 0):
        self.target_idx = target_idx

    def forward(self, data: Data) -> Data:
        data.y = data.y[:, self.target_idx]
        return data


class PrecomputeChi(BaseTransform):
    def forward(self, data: Data) -> Data:
        cip_idx, mask = compute_cip_order(data)
        data.chi = signed_volume_per_atom(data.pos, cip_idx, mask).to(data.pos.dtype)
        return data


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
    max_rows: int | None,
    seed: int,
    pair_subsample: bool = False,
) -> list[Data]:
    """Load a ChIRo pickle split and convert it to a list of PyG Data."""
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

    return out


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

_TASK_SPEC = {
    "rs":      {"files": _RS_FILES,   "target": "RS_label_binary", "normalise": False, "pair": False},
    "docking": {"files": _DOCK_FILES, "target": "top_score",        "normalise": True,  "pair": True},
}


PROCESSED_DIR_DEFAULT = Path("data/processed")


def default_prepared_path(
    dataset: str,
    target: int | None = None,
    processed_dir: str | Path = PROCESSED_DIR_DEFAULT,
) -> Path:
    processed_dir = Path(processed_dir).expanduser()
    if dataset == "qm9":
        if target is None:
            raise ValueError("qm9 requires a target index")
        return processed_dir / f"qm9_target{target}.pt"
    if dataset in ("rs", "docking"):
        return processed_dir / f"{dataset}.pt"
    raise ValueError(dataset)


def load_prepared(path: str | Path) -> dict:
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(
            f"prepared data not found at {path}. run prepare_data.py first."
        )
    return torch.load(path, weights_only=False)


def make_loaders(
    prepared: dict,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    return (
        DataLoader(prepared["train"], batch_size=batch_size, shuffle=True,  num_workers=num_workers),
        DataLoader(prepared["val"],   batch_size=batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(prepared["test"],  batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )


def prepare_chiro(
    dataset: str,
    out_path: str | Path | None = None,
    raw_root: str | Path = "data/ChiRo",
    processed_dir: str | Path = PROCESSED_DIR_DEFAULT,
    max_per_split: int | None = 5000,
    data_seed: int = 0,
) -> Path:
    """Write a prepared .pt file for one ChIRo task (rs or docking)."""
    if dataset not in _TASK_SPEC:
        raise ValueError(dataset)

    out_path = Path(out_path).expanduser() if out_path else default_prepared_path(dataset, processed_dir=processed_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    spec = _TASK_SPEC[dataset]
    raw_root = Path(raw_root).expanduser()
    splits: dict[str, list[Data]] = {}
    for split in ("train", "val", "test"):
        splits[split] = _process_chiro_split(
            pickle_path=raw_root / spec["files"][split],
            target_col=spec["target"],
            max_rows=max_per_split,
            seed=data_seed,
            pair_subsample=spec["pair"],
        )

    mean, std = 0.0, 1.0
    if spec["normalise"]:
        ys = torch.cat([d.y for d in splits["train"]]).view(-1)
        mean = float(ys.mean().item())
        std = float(ys.std().item()) or 1.0
        for split_name in splits:
            for d in splits[split_name]:
                d.y = (d.y - mean) / std

    for split_name in splits:
        for d in splits[split_name]:
            d.y = d.y.view(-1)

    task_name = "classification" if dataset == "rs" else "ranking"
    prepared = {
        "name":          out_path.stem,
        "dataset":       dataset,
        "task":          task_name,
        "data_seed":     data_seed,
        "max_per_split": max_per_split,
        "target":        None,
        "sizes":         {s: len(splits[s]) for s in ("train", "val", "test")},
        "mean":          mean,
        "std":           std,
        **splits,
    }
    torch.save(prepared, out_path)
    return out_path


def prepare_qm9(
    out_path: str | Path | None = None,
    raw_root: str | Path = "data/QM9",
    processed_dir: str | Path = PROCESSED_DIR_DEFAULT,
    target: int = 0,
    train_size: int = 1000,
    val_size: int = 1000,
    test_size: int = 1000,
    data_seed: int = 0,
) -> Path:
    """Write a prepared .pt file for a QM9 target (z-score normalised)."""
    out_path = Path(out_path).expanduser() if out_path else default_prepared_path("qm9", target=target, processed_dir=processed_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    transform = Compose([SetTarget(target), PrecomputeChi()])
    dataset = QM9(root=str(Path(raw_root).expanduser()), transform=transform)
    gen = torch.Generator().manual_seed(data_seed)
    perm = torch.randperm(len(dataset), generator=gen).tolist()
    idx = {
        "train": perm[:train_size],
        "val":   perm[train_size : train_size + val_size],
        "test":  perm[train_size + val_size : train_size + val_size + test_size],
    }
    splits: dict[str, list[Data]] = {s: [dataset[i] for i in idx[s]] for s in idx}

    ys = torch.stack([d.y for d in splits["train"]]).view(-1)
    mean = float(ys.mean().item())
    std = float(ys.std().item()) or 1.0
    for split_name in splits:
        for d in splits[split_name]:
            d.y = (d.y - mean) / std

    prepared = {
        "name":          out_path.stem,
        "dataset":       "qm9",
        "task":          "regression",
        "data_seed":     data_seed,
        "max_per_split": None,
        "target":        target,
        "sizes":         {s: len(splits[s]) for s in ("train", "val", "test")},
        "mean":          mean,
        "std":           std,
        **splits,
    }
    torch.save(prepared, out_path)
    return out_path
