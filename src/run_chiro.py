"""Top-level entry point for ChIRo experiments.

Two tasks:

  --task rs       : R/S binary classification (BCE loss, ROC-AUC + accuracy)
  --task docking  : top_score regression (MSE loss, MAE in raw docking units)

Requires the prepared data file to exist (see `prepare_data.py`):
    uv run python prepare_data.py --dataset rs      --max-per-split 5000 --data-seed 0
    uv run python prepare_data.py --dataset docking --max-per-split 5000 --data-seed 0

Example:
    uv run python run_chiro.py --task rs --config body_4_parity_on --seed 0 --epochs 50
    uv run python run_chiro.py --task docking --config body_n_parity_on --seed 0 --epochs 50
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from data import default_prepared_path, load_prepared, make_loaders
from device import get_device
from train import MODEL_CONFIGS, eval_epoch, mae, roc_auc, accuracy, run_experiment


def main():
    parser = argparse.ArgumentParser(description="ChIRo R/S and docking experiments.")
    parser.add_argument("--task", choices=["rs", "docking"], required=True)
    parser.add_argument("--config", choices=list(MODEL_CONFIGS), required=True,
                        help="One of: " + ", ".join(MODEL_CONFIGS))
    parser.add_argument("--seed", type=int, default=0,
                        help="Training seed (model init, DataLoader shuffle).")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-path", default=None,
                        help="Prepared .pt file. Defaults to data/processed/<task>.pt.")
    parser.add_argument("--results-csv", default="results_chiro.csv")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = get_device(prefer_mps=not args.cpu) if not args.cpu else torch.device("cpu")
    print(f"device = {device}")

    data_path = Path(args.data_path) if args.data_path else default_prepared_path(args.task)
    prepared = load_prepared(data_path)
    train_loader, val_loader, test_loader = make_loaders(prepared, batch_size=args.batch_size)
    mean, std = prepared["mean"], prepared["std"]
    print(
        f"loaded prepared data from {data_path}: "
        f"sizes={prepared['sizes']} data_seed={prepared['data_seed']} "
        f"max_per_split={prepared['max_per_split']}"
    )

    if args.task == "rs":
        task = "classification"
        denorm_std = None
    else:
        task = "ranking"
        denorm_std = None
        print(f"docking target mean={mean:.4f} std={std:.4f} (z-scored for MSE)")

    result = run_experiment(
        config=args.config,
        loaders=(train_loader, val_loader, test_loader),
        task=task,
        n_epochs=args.epochs,
        seed=args.seed,
        device=device,
        denorm_std=denorm_std,
    )

    # Extra metrics on the test set using the best checkpoint.
    extras: dict[str, float] = {}
    if task == "classification":
        from models import MPNNModel
        cfg = MODEL_CONFIGS[args.config]
        model = MPNNModel(layer_cls=cfg["layer_cls"], layer_kwargs=cfg["layer_kwargs"]).to(device)
        model.load_state_dict(result["best_state"])
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for data in test_loader:
                data = data.to(device)
                preds.append(model(data).detach().cpu())
                trues.append(data.y.detach().cpu())
        pred = torch.cat(preds); true = torch.cat(trues)
        extras["test_acc"] = accuracy(pred, true.long())
        extras["test_auc"] = roc_auc(torch.sigmoid(pred), true.long())

    out_row = {
        "task": args.task,
        "config": result["config"],
        "seed": result["seed"],
        "data_seed": prepared["data_seed"],
        "max_per_split": prepared["max_per_split"],
        "epochs": args.epochs,
        "best_val": result["best_val"],
        "test_at_best": result["test_at_best"],
        **extras,
        "n_params": result["n_params"],
    }
    out_path = Path(args.results_csv)
    new_file = not out_path.exists()
    with out_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_row))
        if new_file:
            writer.writeheader()
        writer.writerow(out_row)
    print(f"wrote -> {out_path}")


if __name__ == "__main__":
    main()
