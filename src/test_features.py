"""Invariance sanity checks for the geometric primitives."""
from __future__ import annotations

import numpy as np
import torch

from features import (
    covariance_per_atom,
    lrf_frames,
    signed_volume_per_atom,
)


def _random_rotation(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(3, 3, generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    d = torch.sign(torch.diagonal(R))
    Q = Q * d.unsqueeze(0)
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.to(torch.float32)


def _reflection() -> torch.Tensor:
    return torch.diag(torch.tensor([1.0, 1.0, -1.0]))


def _toy_molecule(seed: int = 0):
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
    """Lex-sorted K x 12 projection-set for atom 0's neighbours."""
    cov = covariance_per_atom(pos, edge_index)
    frames, valid = lrf_frames(cov, parity_sensitive=parity_sensitive)
    assert bool(valid[0]), "toy molecule produced a degenerate covariance"
    r = pos[1:5] - pos[0:1]
    proj = torch.einsum("kra,nr->nka", frames[0], r)
    flat = proj.permute(1, 0, 2).reshape(proj.shape[1], -1)
    # round before lex-sort: eigendecomp signs wiggle at ~1e-7
    arr = flat.detach().cpu().numpy()
    arr_key = np.round(arr, 5)
    order = np.lexsort(arr_key.T[::-1])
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
    assert not torch.allclose(base, ref, atol=1e-3), (
        "4-frame LRF unexpectedly invariant under reflection"
    )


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
