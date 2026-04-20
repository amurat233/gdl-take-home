"""Message-passing layers + shared MPNN backbone."""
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


class DistanceLayer(MessagePassing):
    """2-body message: psi(h_i, h_j, ||r_ij||, e_ij)."""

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


class SignedVolumeLayer(MessagePassing):
    """4-body message: psi(h_i, h_j, ||r_ij||, chi_i, chi_j, e_ij)."""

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


class LRFLayer(MessagePassing):
    """n-body message averaged over sign-flip LRFs (8 if parity_off, 4 if parity_on)."""

    def __init__(
        self,
        emb_dim: int = 64,
        edge_dim: int = 4,
        parity_sensitive: bool = False,
        aggr: str = "add",
    ):
        # node_dim=0 so PyG slices our (N, K, 3, 3) frames tensor on the node axis.
        super().__init__(aggr=aggr, node_dim=0)
        self.emb_dim = emb_dim
        self.edge_dim = edge_dim
        self.parity_sensitive = parity_sensitive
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
        return self.propagate(
            edge_index,
            h=h,
            pos=pos,
            frames=frames,
            frame_valid=frame_valid,
            edge_attr=edge_attr,
        )

    def message(self, h_i, h_j, pos_i, pos_j, frames_i, frame_valid_i, edge_attr):
        r_ij = pos_j - pos_i
        dist = r_ij.norm(dim=-1, keepdim=True)

        proj = torch.einsum("ekra,er->eka", frames_i, r_ij)
        proj = proj * frame_valid_i.view(-1, 1, 1).to(proj.dtype)

        E, K = proj.shape[0], proj.shape[1]

        def rep(x):
            return x.unsqueeze(1).expand(-1, K, -1).reshape(E * K, -1)

        msg_in = torch.cat(
            [rep(h_i), rep(h_j), rep(dist), proj.reshape(E * K, 3), rep(edge_attr)],
            dim=-1,
        )
        return self.mlp_msg(msg_in).view(E, K, -1).mean(dim=1)

    def update(self, aggr_out, h):
        return self.mlp_upd(torch.cat([h, aggr_out], dim=-1))


class MPNNModel(Module):
    """lin_in -> [residual conv]*L -> global_mean_pool -> lin_pred."""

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
        h = self.lin_in(data.x)
        for conv in self.convs:
            inputs = conv.layer_inputs(data)
            h = h + conv(h=h, **inputs)
        h_graph = self.pool(h, data.batch)
        return self.lin_pred(h_graph).view(-1)
