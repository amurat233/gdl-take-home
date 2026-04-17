"""Message-passing layers and shared backbone for the body x parity hierarchy.

Three MessagePassing layers, one per body-order tier:

  - DistanceLayer       : 2-body (parity-off only; parity-on is vacuous here)
  - SignedVolumeLayer   : 4-body, parity_sensitive toggle
  - LRFLayer            : n-body, parity_sensitive toggle (4 vs 8 frames)

All layers implement a `layer_inputs(data)` helper so the MPNNModel backbone
can stay layer-agnostic (no isinstance branching).

Shared with practical_4:
  - mlp_msg / mlp_upd two-layer MLPs with BatchNorm + ReLU
  - add-aggregation
  - residual connections, global mean pool, linear prediction head
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import BatchNorm1d, Linear, Module, ReLU, Sequential
from torch_geometric.nn import MessagePassing, global_mean_pool

from features import covariance_per_atom, lrf_frames


def _make_msg_mlp(in_dim: int, emb_dim: int) -> Sequential:
    return Sequential(
        Linear(in_dim, emb_dim), BatchNorm1d(emb_dim), ReLU(),
        Linear(emb_dim, emb_dim), BatchNorm1d(emb_dim), ReLU(),
    )


def _make_upd_mlp(emb_dim: int) -> Sequential:
    return Sequential(
        Linear(2 * emb_dim, emb_dim), BatchNorm1d(emb_dim), ReLU(),
        Linear(emb_dim, emb_dim), BatchNorm1d(emb_dim), ReLU(),
    )


# ---------------------------------------------------------------------------
# 2-body (parity-off): distance only
# Direct port of practical_4.InvariantMPNNLayer.
# ---------------------------------------------------------------------------

class DistanceLayer(MessagePassing):
    """2-body message: psi(h_i, h_j, ||r_ij||, e_ij).

    Behaviourally identical to practical_4.InvariantMPNNLayer; the only
    addition is a `layer_inputs(data)` hook so the shared backbone can feed
    it the right kwargs without isinstance branching.
    """

    def __init__(self, emb_dim: int = 64, edge_dim: int = 4, aggr: str = "add"):
        super().__init__(aggr=aggr)
        self.emb_dim = emb_dim
        self.edge_dim = edge_dim
        self.mlp_msg = _make_msg_mlp(2 * emb_dim + 1 + edge_dim, emb_dim)
        self.mlp_upd = _make_upd_mlp(emb_dim)

    def layer_inputs(self, data) -> dict[str, Any]:
        return {
            "pos": data.pos,
            "edge_index": data.edge_index,
            "edge_attr": data.edge_attr,
        }

    def forward(self, h, pos, edge_index, edge_attr):
        return self.propagate(edge_index, h=h, pos=pos, edge_attr=edge_attr)

    def message(self, h_i, h_j, pos_i, pos_j, edge_attr):
        dist = (pos_i - pos_j).norm(dim=-1, keepdim=True)
        return self.mlp_msg(torch.cat([h_i, h_j, dist, edge_attr], dim=-1))

    def update(self, aggr_out, h):
        return self.mlp_upd(torch.cat([h, aggr_out], dim=-1))


# ---------------------------------------------------------------------------
# 4-body: signed volume (parity_sensitive=True) or |chi| (parity_sensitive=False)
# ---------------------------------------------------------------------------

class SignedVolumeLayer(MessagePassing):
    """4-body message: psi(h_i, h_j, ||r_ij||, chi_i, chi_j, e_ij).

    When parity_sensitive=False, layer_inputs substitutes |chi| for chi,
    collapsing the pseudoscalar to a true scalar with the same body order.
    """

    def __init__(
        self,
        emb_dim: int = 64,
        edge_dim: int = 4,
        parity_sensitive: bool = True,
        aggr: str = "add",
    ):
        super().__init__(aggr=aggr)
        self.emb_dim = emb_dim
        self.edge_dim = edge_dim
        self.parity_sensitive = parity_sensitive
        # Inputs to msg MLP: h_i, h_j, dist, chi_i, chi_j, edge_attr
        self.mlp_msg = _make_msg_mlp(2 * emb_dim + 1 + 2 + edge_dim, emb_dim)
        self.mlp_upd = _make_upd_mlp(emb_dim)

    def layer_inputs(self, data) -> dict[str, Any]:
        chi = data.chi if self.parity_sensitive else data.chi.abs()
        return {
            "pos": data.pos,
            "chi": chi,
            "edge_index": data.edge_index,
            "edge_attr": data.edge_attr,
        }

    def forward(self, h, pos, chi, edge_index, edge_attr):
        return self.propagate(edge_index, h=h, pos=pos, chi=chi, edge_attr=edge_attr)

    def message(self, h_i, h_j, pos_i, pos_j, chi_i, chi_j, edge_attr):
        dist = (pos_i - pos_j).norm(dim=-1, keepdim=True)
        return self.mlp_msg(
            torch.cat([h_i, h_j, dist, chi_i, chi_j, edge_attr], dim=-1)
        )

    def update(self, aggr_out, h):
        return self.mlp_upd(torch.cat([h, aggr_out], dim=-1))


# ---------------------------------------------------------------------------
# n-body: frame-averaged LRF (8 frames all / 4 right-handed only)
# ---------------------------------------------------------------------------

class LRFLayer(MessagePassing):
    """n-body message: average psi over a set of sign-flip LRFs.

    parity_sensitive=False -> average over all 8 frames     -> E(3)-invariant
    parity_sensitive=True  -> average over 4 right-handed   -> SE(3)-invariant

    Per report Section 3.5 we recompute frames every forward pass from raw pos.
    """

    def __init__(
        self,
        emb_dim: int = 64,
        edge_dim: int = 4,
        parity_sensitive: bool = False,
        aggr: str = "add",
    ):
        # node_dim=0 so that PyG auto-slicing picks dim 0 of our 4-D frames
        # tensor (N, K, 3, 3). The default node_dim=-2 would pick the
        # eigvec axis (size 3) and complain it doesn't match N.
        super().__init__(aggr=aggr, node_dim=0)
        self.emb_dim = emb_dim
        self.edge_dim = edge_dim
        self.parity_sensitive = parity_sensitive
        # Message MLP inputs: h_i, h_j, dist(1), proj(3), edge_attr.
        # NOTE: BN1d normalises across the E*K batch we feed it. This is a
        # symmetric operation over frames, so FA invariance is preserved
        # (Puny et al. 2022, same pattern).
        self.mlp_msg = _make_msg_mlp(2 * emb_dim + 1 + 3 + edge_dim, emb_dim)
        self.mlp_upd = _make_upd_mlp(emb_dim)

    def layer_inputs(self, data) -> dict[str, Any]:
        cov = covariance_per_atom(data.pos, data.edge_index)
        frames, fvalid = lrf_frames(cov, parity_sensitive=self.parity_sensitive)
        return {
            "pos": data.pos,
            "frames": frames,
            "frame_valid": fvalid,
            "edge_index": data.edge_index,
            "edge_attr": data.edge_attr,
        }

    def forward(self, h, pos, frames, frame_valid, edge_index, edge_attr):
        # PyG auto-slices kwargs with shape[0] == num_nodes into _i/_j. We
        # only consume the _i (central-atom) slice of frames/frame_valid.
        return self.propagate(
            edge_index,
            h=h,
            pos=pos,
            frames=frames,
            frame_valid=frame_valid,
            edge_attr=edge_attr,
        )

    def message(self, h_i, h_j, pos_i, pos_j, frames_i, frame_valid_i, edge_attr):
        r_ij = pos_j - pos_i                                          # (E, 3)
        dist = r_ij.norm(dim=-1, keepdim=True)                        # (E, 1)

        # frames_i columns are eigenvectors, so (g^T r)_a = eigvec_a . r:
        proj = torch.einsum("ekra,er->eka", frames_i, r_ij)           # (E, K, 3)
        # Zero projections for degenerate covariances (distance-only fallback).
        proj = proj * frame_valid_i.view(-1, 1, 1).to(proj.dtype)

        E, K = proj.shape[0], proj.shape[1]

        # Stack K frame-copies along batch dim -> one MLP call, reshape + mean.
        def rep(x):
            return x.unsqueeze(1).expand(-1, K, -1).reshape(E * K, -1)

        msg_in = torch.cat(
            [rep(h_i), rep(h_j), rep(dist), proj.reshape(E * K, 3), rep(edge_attr)],
            dim=-1,
        )
        return self.mlp_msg(msg_in).view(E, K, -1).mean(dim=1)        # (E, d)

    def update(self, aggr_out, h):
        return self.mlp_upd(torch.cat([h, aggr_out], dim=-1))


# ---------------------------------------------------------------------------
# Shared backbone (port of practical_4.MPNNModel, layer-agnostic)
# ---------------------------------------------------------------------------

class MPNNModel(Module):
    """lin_in -> [residual conv]*L -> global_mean_pool -> lin_pred.

    Takes any layer class exposing `.layer_inputs(data)` returning the kwargs
    for its forward, so we don't need isinstance branching.
    """

    def __init__(
        self,
        layer_cls: type,
        layer_kwargs: dict | None = None,
        num_layers: int = 4,
        emb_dim: int = 64,
        in_dim: int = 11,
        edge_dim: int = 4,
        out_dim: int = 1,
    ):
        super().__init__()
        layer_kwargs = dict(layer_kwargs or {})
        self.lin_in = Linear(in_dim, emb_dim)
        self.convs = nn.ModuleList(
            [layer_cls(emb_dim=emb_dim, edge_dim=edge_dim, **layer_kwargs) for _ in range(num_layers)]
        )
        self.pool = global_mean_pool
        self.lin_pred = Linear(emb_dim, out_dim)

    def forward(self, data):
        h = self.lin_in(data.x)                          # (n, in_dim) -> (n, d)
        for conv in self.convs:
            inputs = conv.layer_inputs(data)
            h = h + conv(h=h, **inputs)                  # residual
        h_graph = self.pool(h, data.batch)               # (n, d) -> (B, d)
        return self.lin_pred(h_graph).view(-1)           # (B,)
