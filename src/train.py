"""Training loops, metrics, and experiment runner.

Keep everything flat and inline; this is a one-off project. Metrics are
tiny helpers rather than a separate module.

MODEL_CONFIGS enumerates the 5 cells of the body-order x parity taxonomy
from the report, each with the MessagePassing layer class and kwargs.
"""
from __future__ import annotations

import copy
import time
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader as _DataLoader
from tqdm.auto import tqdm

from device import seed_everything
from models import DistanceLayer, LRFLayer, MPNNModel, SignedVolumeLayer


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def mae(pred: torch.Tensor, true: torch.Tensor, std: float | None = None) -> float:
    """Mean absolute error, optionally denormalised by std (physical units)."""
    err = (pred - true).abs()
    if std is not None:
        err = err * std
    return float(err.mean().item())


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = (logits > 0).long() if logits.ndim == 1 else logits.argmax(dim=-1)
    return float((preds == y).float().mean().item())


def roc_auc(probs: torch.Tensor, y: torch.Tensor) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y.cpu().numpy(), probs.cpu().numpy()))


def sign_accuracy(pred: torch.Tensor, true: torch.Tensor) -> float:
    return float((torch.sign(pred) == torch.sign(true)).float().mean().item())


@torch.no_grad()
def ranking_accuracy(
    model: nn.Module,
    loader: _DataLoader,
    device: torch.device,
) -> float:
    """Enantiomer ranking accuracy on the ChIRo docking split.

    For each enantiomer pair in the split, average the model's predictions
    across all conformers of each stereoisomer, then check whether the sign
    of (pred_0 - pred_1) matches the sign of (true_0 - true_1). Pairs with
    exactly one member present are skipped. A parity-insensitive model
    produces identical predictions for enantiomer pairs (identical distance
    graph), so every pair is a tie and accuracy collapses to 0.5 once ties
    are broken randomly.
    """
    from collections import defaultdict
    model.eval()
    sum_pred: dict[tuple[int, int], float] = defaultdict(float)
    sum_true: dict[tuple[int, int], float] = defaultdict(float)
    n_seen: dict[tuple[int, int], int] = defaultdict(int)
    for data in tqdm(loader, desc="rank-eval", leave=False, unit="batch"):
        data = data.to(device)
        p = model(data).detach().cpu()
        t = data.y.detach().cpu()
        pid = data.pair_id.detach().cpu()
        sid = data.stereo_id.detach().cpu()
        for i in range(p.numel()):
            key = (int(pid[i]), int(sid[i]))
            sum_pred[key] += float(p[i])
            sum_true[key] += float(t[i])
            n_seen[key] += 1

    pair_keys = {k[0] for k in sum_pred}
    correct = 0
    total = 0
    for pk in pair_keys:
        a, b = (pk, 0), (pk, 1)
        if a not in sum_pred or b not in sum_pred:
            continue
        pred_diff = sum_pred[a] / n_seen[a] - sum_pred[b] / n_seen[b]
        true_diff = sum_true[a] / n_seen[a] - sum_true[b] / n_seen[b]
        if pred_diff * true_diff > 0:
            correct += 1
        elif pred_diff == 0.0 or true_diff == 0.0:
            correct += 0  # conservative: exact ties count as incorrect
        total += 1
    return correct / max(total, 1)


# ---------------------------------------------------------------------------
# Loops (ported from practical_4 train/eval)
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    loader: _DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable,
    device: torch.device,
) -> float:
    model.train()
    total = 0.0
    n = 0
    pbar = tqdm(loader, desc="train", leave=False, unit="batch")
    for data in pbar:
        data = data.to(device)
        optimizer.zero_grad()
        y_pred = model(data)
        loss = loss_fn(y_pred, data.y)
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * int(data.num_graphs)
        n += int(data.num_graphs)
        pbar.set_postfix(loss=f"{total / max(n, 1):.4f}")
    return total / max(n, 1)


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: _DataLoader,
    metric_fn: Callable,
    device: torch.device,
    denorm_std: float | None = None,
) -> float:
    model.eval()
    preds, trues = [], []
    for data in tqdm(loader, desc="eval", leave=False, unit="batch"):
        data = data.to(device)
        preds.append(model(data).detach().cpu())
        trues.append(data.y.detach().cpu())
    pred = torch.cat(preds)
    true = torch.cat(trues)
    if denorm_std is not None:
        return metric_fn(pred, true, denorm_std)
    return metric_fn(pred, true)


# ---------------------------------------------------------------------------
# Model configs (one per cell of the body-order x parity taxonomy)
# ---------------------------------------------------------------------------
#
# Keys: body_{order}_parity_{on|off}. Body order 3 is absent because the
# theorem in report Section 3.3 shows no parity-sensitive scalar exists
# below 4-body. body_2_parity_off is the distance baseline (parity flavour
# is vacuous at body 2; there is no body_2_parity_on cell).

MODEL_CONFIGS: dict[str, dict] = {
    "body_2_parity_off": dict(layer_cls=DistanceLayer,     layer_kwargs={}),
    "body_4_parity_on":  dict(layer_cls=SignedVolumeLayer, layer_kwargs={"parity_sensitive": True}),
    "body_4_parity_off": dict(layer_cls=SignedVolumeLayer, layer_kwargs={"parity_sensitive": False}),
    "body_n_parity_off": dict(layer_cls=LRFLayer,          layer_kwargs={"parity_sensitive": False}),
    "body_n_parity_on":  dict(layer_cls=LRFLayer,          layer_kwargs={"parity_sensitive": True}),
}


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    config: str,
    loaders: tuple[_DataLoader, _DataLoader, _DataLoader],
    *,
    task: str,
    n_epochs: int,
    seed: int,
    device: torch.device,
    in_dim: int = 11,
    edge_dim: int = 4,
    emb_dim: int = 64,
    num_layers: int = 4,
    denorm_std: float | None = None,
    log_every: int = 10,
) -> dict:
    """Train one (config, seed) run end-to-end.

    Args:
        config: key into MODEL_CONFIGS (e.g. "body_4_parity_on").
        loaders: (train, val, test) dataloaders.
        task: "regression" (QM9: MSE loss, MAE metric) or
              "classification" (ChIRo R/S: BCE, ROC-AUC) or
              "optrot" (ChIRo optical rotation: MSE, MAE + sign_accuracy).
        n_epochs: number of training epochs.
        seed: random seed.
        device: training device.
        denorm_std: z-score std used to un-normalise regression targets for
            MAE reporting (QM9 only). None for classification.

    Returns:
        dict with keys: best_val, test_at_best, history (list of per-epoch tuples).
    """
    seed_everything(seed)
    train_loader, val_loader, test_loader = loaders

    cfg = MODEL_CONFIGS[config]
    out_dim = 1
    model = MPNNModel(
        layer_cls=cfg["layer_cls"],
        layer_kwargs=cfg["layer_kwargs"],
        num_layers=num_layers,
        emb_dim=emb_dim,
        in_dim=in_dim,
        edge_dim=edge_dim,
        out_dim=out_dim,
    ).to(device)

    n_params = sum(int(np.prod(p.shape)) for p in model.parameters())
    print(f"[{config} seed={seed}] params={n_params} device={device}")

    if task in ("regression", "optrot"):
        loss_fn = nn.functional.mse_loss
        val_metric = mae
        better = lambda new, best: (best is None) or (new < best)
        mode = "min"
    elif task == "classification":
        loss_fn = lambda p, y: nn.functional.binary_cross_entropy_with_logits(p, y.float())
        val_metric = lambda pred, true: roc_auc(torch.sigmoid(pred), true)
        better = lambda new, best: (best is None) or (new > best)
        mode = "max"
    elif task == "ranking":
        loss_fn = nn.functional.mse_loss
        val_metric = None  # computed via ranking_accuracy(model, loader, device)
        better = lambda new, best: (best is None) or (new > best)
        mode = "max"
    else:
        raise ValueError(f"unknown task {task!r}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=mode, factor=0.9, patience=5, min_lr=1e-5
    )

    best_val = None
    test_at_best = None
    best_state = None
    history = []

    def _eval(loader):
        if task == "ranking":
            return ranking_accuracy(model, loader, device)
        return eval_epoch(
            model, loader, val_metric, device,
            denorm_std=denorm_std if task == "regression" else None,
        )

    t0 = time.time()
    epoch_bar = tqdm(range(1, n_epochs + 1), desc=f"{config}", unit="epoch")
    for epoch in epoch_bar:
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        val_score = _eval(val_loader)

        if better(val_score, best_val):
            best_val = val_score
            test_at_best = _eval(test_loader)
            best_state = copy.deepcopy(model.state_dict())

        scheduler.step(val_score)
        history.append((epoch, float(train_loss), float(val_score), float(test_at_best)))
        epoch_bar.set_postfix(
            train=f"{train_loss:.4f}", val=f"{val_score:.4f}", best=f"{best_val:.4f}"
        )
        if epoch % log_every == 0 or epoch == n_epochs:
            lr = optimizer.param_groups[0]["lr"]
            tqdm.write(
                f"  ep {epoch:03d} | lr {lr:.6f} | train {train_loss:.5f} | "
                f"val {val_score:.5f} | test@best {test_at_best:.5f}"
            )

    train_time = (time.time() - t0) / 60
    print(f"[{config} seed={seed}] best_val={best_val:.5f} test@best={test_at_best:.5f} time={train_time:.1f}m")

    return {
        "config": config,
        "seed": seed,
        "best_val": float(best_val),
        "test_at_best": float(test_at_best),
        "history": history,
        "n_params": n_params,
        "best_state": best_state,
    }
