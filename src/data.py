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
# ChIRo loaders (stubbed until dataset is in hand)
# ---------------------------------------------------------------------------

def load_chiro_rs(*args, **kwargs):
    """ChIRo R/S classification split. TODO: port from keiradams/ChIRo."""
    raise NotImplementedError(
        "ChIRo R/S loader not yet implemented. See keiradams/ChIRo for the dataset."
    )


def load_chiro_optrot(*args, **kwargs):
    """ChIRo optical-rotation regression split. TODO: port from keiradams/ChIRo."""
    raise NotImplementedError(
        "ChIRo optical-rotation loader not yet implemented. See keiradams/ChIRo."
    )
