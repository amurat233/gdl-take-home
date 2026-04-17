"""Invariance sanity checks for the three geometric primitives.

Four asserts covering the 4-body and n-body features:

  1. signed volume: rotation preserves (SO(3)-invariant).
  2. signed volume: reflection flips sign (parity-sensitive pseudoscalar).
  3. LRF with all 8 frames: rotation AND reflection preserve (E(3)-invariant).
  4. LRF with 4 right-handed frames: SO(3)-invariant but NOT E(3)-invariant
     (reflection must change the projection set).

Runnable as:
    uv run pytest test_features.py
    uv run python test_features.py
"""
from __future__ import annotations

import numpy as np
import torch

from features import (
    covariance_per_atom,
    lrf_frames,
    signed_volume_per_atom,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_rotation(seed: int) -> torch.Tensor:
    """Uniformly random SO(3) matrix via QR of a Gaussian matrix + det fix."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(3, 3, generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    # Fix signs so Q is a proper rotation (det = +1).
    d = torch.sign(torch.diagonal(R))
    Q = Q * d.unsqueeze(0)
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.to(torch.float32)


def _reflection() -> torch.Tensor:
    """A fixed improper rotation (reflection through the xy-plane)."""
    return torch.diag(torch.tensor([1.0, 1.0, -1.0]))


def _toy_molecule(seed: int = 0):
    """A single atom (central = 0) with 4 neighbours (idx 1..4).

    Returns:
        pos: (5, 3) atom positions.
        cip_idx: (5, 3) with cip_idx[0] = [1, 2, 3] (top-3 neighbours).
        mask: (5,) bool, only atom 0 is valid.
        edge_index: (2, 8) directed pairs (0,1), (1,0), (0,2), (2,0), ...
    """
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(5, 3, generator=g)
    cip_idx = torch.zeros(5, 3, dtype=torch.long)
    cip_idx[0] = torch.tensor([1, 2, 3])
    mask = torch.zeros(5, dtype=torch.bool)
    mask[0] = True
    edges = []
    for j in range(1, 5):
        edges.append([0, j])
        edges.append([j, 0])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return pos, cip_idx, mask, edge_index


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_signed_volume_reflection_flips_sign():
    pos, cip_idx, mask, _ = _toy_molecule(seed=1)
    P = _reflection()
    chi = signed_volume_per_atom(pos, cip_idx, mask)[0].item()
    chi_ref = signed_volume_per_atom(pos @ P.t(), cip_idx, mask)[0].item()
    assert abs(chi + chi_ref) < 1e-5, f"expected chi_ref = -chi, got chi={chi} chi_ref={chi_ref}"


def test_signed_volume_rotation_preserves():
    pos, cip_idx, mask, _ = _toy_molecule(seed=2)
    Q = _random_rotation(seed=123)
    chi = signed_volume_per_atom(pos, cip_idx, mask)[0].item()
    chi_rot = signed_volume_per_atom(pos @ Q.t(), cip_idx, mask)[0].item()
    assert abs(chi - chi_rot) < 1e-4, f"expected chi_rot == chi, got chi={chi} chi_rot={chi_rot}"


def _lrf_sorted_projection_set(pos, edge_index, parity_sensitive):
    """Compute projections of r_{0j} in every LRF at atom 0, then return a
    canonical (sorted) representation so we can compare two configurations
    up to frame ordering.

    We sort the K rows *lexicographically* (each row is a full 12-dim
    projection vector for one frame). Per-column sort would be too weak: the
    sign-pattern multiset is balanced per column for both right-handed and
    left-handed sets, so per-column sorts coincide under reflection. Row-wise
    lex sort preserves the set-identity we actually care about.
    """
    cov = covariance_per_atom(pos, edge_index)
    frames, valid = lrf_frames(cov, parity_sensitive=parity_sensitive)
    assert bool(valid[0]), "toy molecule produced a degenerate covariance"
    # neighbours of atom 0 are atoms 1..4
    r = pos[1:5] - pos[0:1]                                    # (4, 3)
    # frames[0] : (K, 3, 3). Project each r onto each frame.
    proj = torch.einsum("kra,nr->nka", frames[0], r)           # (4, K, 3)
    # Flatten each frame's projection into a 12-dim vector -> (K, 12)
    flat = proj.permute(1, 0, 2).reshape(proj.shape[1], -1)
    # Round to stabilise lex order under tiny numerical noise introduced by
    # the eigendecomp (signs can wiggle at 1e-7 level).
    arr = flat.detach().cpu().numpy()
    arr_key = np.round(arr, 5)
    order = np.lexsort(arr_key.T[::-1])                        # lex by col 0 first
    return torch.from_numpy(arr[order])


def test_lrf_8frame_is_E3_invariant():
    pos, _, _, edge_index = _toy_molecule(seed=3)
    Q = _random_rotation(seed=7)
    P = _reflection()

    base = _lrf_sorted_projection_set(pos, edge_index, parity_sensitive=False)
    rot  = _lrf_sorted_projection_set(pos @ Q.t(), edge_index, parity_sensitive=False)
    ref  = _lrf_sorted_projection_set(pos @ P.t(), edge_index, parity_sensitive=False)

    assert torch.allclose(base, rot, atol=1e-4), "8-frame LRF not SO(3)-invariant"
    assert torch.allclose(base, ref, atol=1e-4), "8-frame LRF not reflection-invariant"


def test_lrf_4frame_breaks_under_reflection():
    pos, _, _, edge_index = _toy_molecule(seed=4)
    Q = _random_rotation(seed=11)
    P = _reflection()

    base = _lrf_sorted_projection_set(pos, edge_index, parity_sensitive=True)
    rot  = _lrf_sorted_projection_set(pos @ Q.t(), edge_index, parity_sensitive=True)
    ref  = _lrf_sorted_projection_set(pos @ P.t(), edge_index, parity_sensitive=True)

    assert torch.allclose(base, rot, atol=1e-4), "4-frame LRF not SO(3)-invariant"
    # Reflection must change the projection set (otherwise the 4-frame LRF
    # would be O(3)-invariant and thus chirality-blind, defeating its purpose).
    assert not torch.allclose(base, ref, atol=1e-3), (
        "4-frame LRF unexpectedly invariant under reflection"
    )


# ---------------------------------------------------------------------------
# Run tests manually when invoked directly (not via pytest).
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_signed_volume_reflection_flips_sign,
        test_signed_volume_rotation_preserves,
        test_lrf_8frame_is_E3_invariant,
        test_lrf_4frame_breaks_under_reflection,
    ]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print("\nall feature invariance tests passed")
