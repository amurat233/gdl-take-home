"""Geometric feature computation for the body-order x parity hierarchy.

Implements the three feature primitives used by models.py:

  - pairwise_distance(pos, edge_index)           -> 2-body scalar
  - signed_volume_per_atom(pos, cip_idx, mask)   -> 4-body pseudoscalar
  - covariance_per_atom + lrf_frames             -> n-body LRF

The signed volume requires a deterministic neighbour ordering; we use
Chem.CanonicalRankAtoms(breakTies=False) as a CIP proxy (standard shortcut
used by MolKGNN, ChIRo). See report Section 6.2 for the limitation caveat.

Batching note: `cip_idx` is per-sample (PyG would need manual offsetting for
node indices in a batch), so we precompute `chi = signed_volume_per_atom(...)`
inside the PrecomputeChi transform in data.py and store it as a node-level
(N,1) tensor. Then PyG batching is trivial.
"""
from __future__ import annotations

import torch
from rdkit import Chem
from rdkit.Chem import rdmolops
from rdkit.Geometry import Point3D
from torch_geometric.utils import scatter

from device import eigh_safe

# ---------------------------------------------------------------------------
# RDKit interop (ported from practical_4.to_rdkit + helpers)
# ---------------------------------------------------------------------------

# Matches practical_4's node feature encoding. First 5 one-hot slots are:
#     ["F", "C", "Cl", "Br", "I"]   (plus "H"/"Unknown" etc. past idx 5).
# QM9 in PyG encodes atom type in data.x[:, :5] (see practical_4 line ~150).
_ALLOWABLE_ATOMS = ["F", "C", "Cl", "Br", "I", "H", "Unknown"]


def _to_atom(t: torch.Tensor) -> str:
    try:
        return _ALLOWABLE_ATOMS[int(t.argmax())]
    except Exception:
        return "C"


def _to_bond_index(t: torch.Tensor) -> int:
    t_s = t.squeeze()
    idx = int(torch.dot(t_s, torch.arange(t_s.numel(), dtype=torch.float, device=t.device)).item())
    return [1, 2, 3, 4][idx]


def to_rdkit(data) -> Chem.Mol:
    """Build an RDKit Mol from a PyG QM9 Data (no coordinates attached).

    Direct port of practical_4.to_rdkit without the position-writing branch
    (we only need topology for CIP ranking).
    """
    node_list = [_to_atom(data.x[i][:5]) for i in range(data.x.size(0))]

    mol = Chem.RWMol()
    node_to_idx: dict[int, int] = {}
    invalid_idx: set[int] = set()
    for i, sym in enumerate(node_list):
        if sym in ("Stop", "H"):
            invalid_idx.add(i)
            continue
        node_to_idx[i] = mol.AddAtom(Chem.Atom(sym))

    added: set[str] = set()
    for e in range(data.edge_index.size(1)):
        ix = int(data.edge_index[0, e])
        iy = int(data.edge_index[1, e])
        if data.edge_attr[e].sum() == 0:
            continue
        if ix in invalid_idx or iy in invalid_idx:
            continue
        if str((ix, iy)) in added or str((iy, ix)) in added:
            continue
        bond = _to_bond_index(data.edge_attr[e])
        if bond == 1:
            bt = Chem.rdchem.BondType.SINGLE
        elif bond == 2:
            bt = Chem.rdchem.BondType.DOUBLE
        elif bond == 3:
            bt = Chem.rdchem.BondType.TRIPLE
        else:
            bt = Chem.rdchem.BondType.SINGLE
        mol.AddBond(node_to_idx[ix], node_to_idx[iy], bt)
        added.add(str((ix, iy)))

    mol = mol.GetMol()
    frags = rdmolops.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    largest = max(frags, default=mol, key=lambda m: m.GetNumAtoms())
    return largest, node_to_idx


# ---------------------------------------------------------------------------
# 2-body, parity-off: pairwise distance (O(3)-invariant)
# ---------------------------------------------------------------------------

def pairwise_distance(pos: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Return ||r_i - r_j||_2 per edge, shape (E, 1)."""
    src, dst = edge_index[0], edge_index[1]
    return (pos[src] - pos[dst]).norm(dim=-1, keepdim=True)


# ---------------------------------------------------------------------------
# 4-body, parity-on: CIP-ordered signed tetrahedral volume
# (parity_off variant simply takes |chi| at the layer level, see models.py)
# ---------------------------------------------------------------------------

def compute_cip_order(data) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a CIP-style ordered triple of neighbour indices per atom.

    Returns:
        cip_idx: (N, 3) int64. For atoms with >=3 neighbours where the top-3
                 CIP ranks are strictly distinct, these are the global node
                 indices of the three top-priority neighbours (descending
                 priority). Zeros elsewhere (mask them out before use).
        mask:    (N,) bool. True iff the atom has a valid ordered triple.

    Uses Chem.CanonicalRankAtoms(mol, breakTies=False) as a CIP proxy. Full
    CIP-2013 is out of scope; this shortcut is standard in MolKGNN / ChIRo.
    """
    N = int(data.x.size(0))
    cip_idx = torch.zeros(N, 3, dtype=torch.long)
    mask = torch.zeros(N, dtype=torch.bool)

    mol, node_to_idx = to_rdkit(data)
    if mol.GetNumAtoms() == 0:
        return cip_idx, mask

    # Build inverse map: rdkit atom idx -> original PyG node idx.
    idx_to_node = {v: k for k, v in node_to_idx.items()}

    try:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    except Exception:
        return cip_idx, mask

    # For every heavy atom in the mol, look at its bonded neighbours, grab
    # their CIP ranks, and if the top-3 ranks are strictly ordered pick them.
    for rd_a in mol.GetAtoms():
        rd_i = rd_a.GetIdx()
        node_i = idx_to_node.get(rd_i)
        if node_i is None:
            continue
        neighbours = [(ranks[nb.GetIdx()], nb.GetIdx()) for nb in rd_a.GetNeighbors()]
        if len(neighbours) < 3:
            continue
        # Sort by descending CIP rank (higher rank = higher priority proxy).
        neighbours.sort(key=lambda t: t[0], reverse=True)
        top3 = neighbours[:3]
        # Require strict ordering on the top 3 (no ties among highest-priority).
        r0, r1, r2 = top3[0][0], top3[1][0], top3[2][0]
        if not (r0 > r1 > r2):
            continue
        cip_idx[node_i, 0] = idx_to_node[top3[0][1]]
        cip_idx[node_i, 1] = idx_to_node[top3[1][1]]
        cip_idx[node_i, 2] = idx_to_node[top3[2][1]]
        mask[node_i] = True

    return cip_idx, mask


def compute_cip_order_from_mol(mol) -> tuple[torch.Tensor, torch.Tensor]:
    """Same as compute_cip_order but for an already-constructed RDKit mol.

    Assumes PyG node indices == RDKit atom indices (the case for the ChIRo
    loaders, which build the PyG Data directly from the mol).
    """
    N = mol.GetNumAtoms()
    cip_idx = torch.zeros(N, 3, dtype=torch.long)
    mask = torch.zeros(N, dtype=torch.bool)
    if N == 0:
        return cip_idx, mask
    try:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    except Exception:
        return cip_idx, mask
    for a in mol.GetAtoms():
        i = a.GetIdx()
        neighbours = [(ranks[nb.GetIdx()], nb.GetIdx()) for nb in a.GetNeighbors()]
        if len(neighbours) < 3:
            continue
        neighbours.sort(key=lambda t: t[0], reverse=True)
        r0, r1, r2 = neighbours[0][0], neighbours[1][0], neighbours[2][0]
        if not (r0 > r1 > r2):
            continue
        cip_idx[i, 0] = neighbours[0][1]
        cip_idx[i, 1] = neighbours[1][1]
        cip_idx[i, 2] = neighbours[2][1]
        mask[i] = True
    return cip_idx, mask


def signed_volume_per_atom(
    pos: torch.Tensor, cip_idx: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Per-atom signed volume chi = v1 . (v2 x v3), shape (N, 1).

    v_k = pos[cip_idx[:, k]] - pos, with the atom itself as the central r_4.
    Zeroed out where mask is False. Pure torch, vectorised, differentiable
    w.r.t. pos (cip_idx and mask are discrete preprocessing inputs).
    """
    N = pos.size(0)
    if N == 0:
        return torch.zeros(0, 1, device=pos.device, dtype=pos.dtype)

    v1 = pos[cip_idx[:, 0]] - pos
    v2 = pos[cip_idx[:, 1]] - pos
    v3 = pos[cip_idx[:, 2]] - pos
    # Scalar triple product == det[v1 v2 v3].
    chi = (v1 * torch.cross(v2, v3, dim=-1)).sum(dim=-1, keepdim=True)
    chi = chi * mask.to(chi.dtype).unsqueeze(-1)
    return chi  # (N, 1)


# ---------------------------------------------------------------------------
# n-body: covariance-based LRF with sign-flip frame averaging
# (parity_off: 8 frames = E(3)-invariant; parity_on: 4 right-handed = SE(3))
# ---------------------------------------------------------------------------

# The 8 sign-flip frames: each row is (alpha_1, alpha_2, alpha_3) in {-1,+1}.
# After we force det(eigvec_matrix) = +1 below, the 4 right-handed frames
# are exactly the rows whose product equals +1.
SIGN_FLIP_SIGNS: torch.Tensor = torch.tensor(
    [
        [+1, +1, +1],
        [+1, +1, -1],
        [+1, -1, +1],
        [+1, -1, -1],
        [-1, +1, +1],
        [-1, +1, -1],
        [-1, -1, +1],
        [-1, -1, -1],
    ],
    dtype=torch.float32,
)
RIGHT_HANDED_MASK: torch.Tensor = SIGN_FLIP_SIGNS.prod(dim=1) > 0  # (8,) bool
# Pre-sliced to avoid cross-device boolean indexing inside lrf_frames: with
# SIGN_FLIP_SIGNS on MPS and a CPU mask, MPS silently falls back to CPU every
# forward pass, which dominated the parity_on runtime.
RIGHT_HANDED_SIGNS: torch.Tensor = SIGN_FLIP_SIGNS[RIGHT_HANDED_MASK]  # (4, 3)


def covariance_per_atom(pos: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Per-atom covariance Sigma_i = mean_{j in N_i} r_ij r_ij^T.

    Returns: (N, 3, 3). Atoms with no neighbours get a zero matrix.
    """
    src, dst = edge_index[0], edge_index[1]
    r_ij = pos[dst] - pos[src]                        # (E, 3)
    outer = r_ij.unsqueeze(-1) * r_ij.unsqueeze(-2)   # (E, 3, 3)
    N = int(pos.size(0))
    cov = scatter(outer, src, dim=0, dim_size=N, reduce="mean")  # (N, 3, 3)
    return cov


def lrf_frames(
    cov: torch.Tensor,
    parity_sensitive: bool,
    eig_tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the per-atom set of sign-flip frames.

    Args:
        cov: (N, 3, 3) covariance matrices.
        parity_sensitive: if True, return only the 4 right-handed frames;
            otherwise all 8 sign-flip frames.
        eig_tol: minimum eigenvalue-gap required for the frame to be valid.

    Returns:
        frames:      (N, K, 3, 3) with columns = sign-flipped eigenvectors.
                     K = 4 if parity_sensitive else 8.
        frame_valid: (N,) bool. False where eigenvalues are too degenerate
                     (frame ill-defined; caller should zero out the message).
    """
    # eigh returns ascending eigenvalues. We want descending (largest variance
    # axis first) so that the base eigenvector matrix has a canonical ordering.
    eigvals, eigvecs = eigh_safe(cov)                # ascending
    eigvals = eigvals.flip(-1)                       # descending
    eigvecs = eigvecs.flip(-1)                       # reorder columns to match

    # Force det(E) = +1 by flipping the last eigenvector column where det < 0.
    # After this, "right-handed" frames = sign patterns with product +1,
    # which makes RIGHT_HANDED_MASK a clean constant (see module-level).
    dets = torch.linalg.det(eigvecs)                 # (N,)
    neg = dets < 0
    eigvecs = eigvecs.clone()
    eigvecs[neg, :, 2] = -eigvecs[neg, :, 2]

    # Validity: smallest pairwise gap must exceed tolerance. Eigenvalues are
    # descending, so adjacent gaps are the only ones that matter (gap_02 is
    # bounded below by gap_01 + gap_12, but checking all pairs is cheap).
    g01 = (eigvals[..., 0] - eigvals[..., 1]).abs()
    g12 = (eigvals[..., 1] - eigvals[..., 2]).abs()
    g02 = (eigvals[..., 0] - eigvals[..., 2]).abs()
    min_gap = torch.minimum(torch.minimum(g01, g12), g02)
    frame_valid = min_gap > eig_tol                  # (N,) bool

    # Select 4 or 8 sign patterns, broadcast to every atom.
    base_signs = RIGHT_HANDED_SIGNS if parity_sensitive else SIGN_FLIP_SIGNS
    signs = base_signs.to(eigvecs.device).to(eigvecs.dtype)

    # eigvecs: (N, 3, 3) with columns = eigenvectors.
    # signs:   (K, 3); signs[k, a] flips column a of the k-th frame.
    # result:  (N, K, 3, 3) where frames[n, k, r, a] = eigvecs[n, r, a] * signs[k, a].
    frames = eigvecs.unsqueeze(1) * signs[None, :, None, :]
    return frames, frame_valid
