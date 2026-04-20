"""Geometric feature primitives: distance, signed volume, covariance LRF."""
from __future__ import annotations

import torch
from rdkit import Chem
from rdkit.Chem import rdmolops
from rdkit.Geometry import Point3D
from torch_geometric.utils import scatter

from device import eigh_safe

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
    """Build an RDKit Mol from a PyG QM9 Data (topology only, no coords)."""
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


def pairwise_distance(pos: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    src, dst = edge_index[0], edge_index[1]
    return (pos[src] - pos[dst]).norm(dim=-1, keepdim=True)


def compute_cip_order(data) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-atom ordered triple of top-3 CIP neighbour indices + validity mask."""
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

    for rd_a in mol.GetAtoms():
        rd_i = rd_a.GetIdx()
        node_i = idx_to_node.get(rd_i)
        if node_i is None:
            continue
        neighbours = [(ranks[nb.GetIdx()], nb.GetIdx()) for nb in rd_a.GetNeighbors()]
        if len(neighbours) < 3:
            continue
        neighbours.sort(key=lambda t: t[0], reverse=True)
        top3 = neighbours[:3]
        r0, r1, r2 = top3[0][0], top3[1][0], top3[2][0]
        if not (r0 > r1 > r2):
            continue
        cip_idx[node_i, 0] = idx_to_node[top3[0][1]]
        cip_idx[node_i, 1] = idx_to_node[top3[1][1]]
        cip_idx[node_i, 2] = idx_to_node[top3[2][1]]
        mask[node_i] = True

    return cip_idx, mask


def compute_cip_order_from_mol(mol) -> tuple[torch.Tensor, torch.Tensor]:
    """compute_cip_order for an already-built mol (PyG idx == RDKit idx)."""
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
    """Per-atom signed volume chi = v1 . (v2 x v3), shape (N, 1)."""
    N = pos.size(0)
    if N == 0:
        return torch.zeros(0, 1, device=pos.device, dtype=pos.dtype)

    v1 = pos[cip_idx[:, 0]] - pos
    v2 = pos[cip_idx[:, 1]] - pos
    v3 = pos[cip_idx[:, 2]] - pos
    chi = (v1 * torch.cross(v2, v3, dim=-1)).sum(dim=-1, keepdim=True)
    chi = chi * mask.to(chi.dtype).unsqueeze(-1)
    return chi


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
RIGHT_HANDED_MASK: torch.Tensor = SIGN_FLIP_SIGNS.prod(dim=1) > 0
RIGHT_HANDED_SIGNS: torch.Tensor = SIGN_FLIP_SIGNS[RIGHT_HANDED_MASK]


def covariance_per_atom(pos: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Per-atom covariance Sigma_i = mean_{j in N_i} r_ij r_ij^T, (N, 3, 3)."""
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
    """Per-atom sign-flip frames: 4 right-handed if parity_sensitive else all 8."""
    eigvals, eigvecs = eigh_safe(cov)
    eigvals = eigvals.flip(-1)
    eigvecs = eigvecs.flip(-1)

    # Force det(E) = +1 so right-handed frames correspond to product-+1 sign rows.
    dets = torch.linalg.det(eigvecs)
    neg = dets < 0
    eigvecs = eigvecs.clone()
    eigvecs[neg, :, 2] = -eigvecs[neg, :, 2]

    g01 = (eigvals[..., 0] - eigvals[..., 1]).abs()
    g12 = (eigvals[..., 1] - eigvals[..., 2]).abs()
    g02 = (eigvals[..., 0] - eigvals[..., 2]).abs()
    min_gap = torch.minimum(torch.minimum(g01, g12), g02)
    frame_valid = min_gap > eig_tol

    base_signs = RIGHT_HANDED_SIGNS if parity_sensitive else SIGN_FLIP_SIGNS
    signs = base_signs.to(eigvecs.device).to(eigvecs.dtype)
    frames = eigvecs.unsqueeze(1) * signs[None, :, None, :]
    return frames, frame_valid
