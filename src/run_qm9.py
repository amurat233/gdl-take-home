"""QM9 entry point."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from data import default_prepared_path, load_prepared, make_loaders
from device import get_device
from train import MODEL_CONFIGS, run_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=list(MODEL_CONFIGS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--target", type=int, default=0,
                        help="QM9 column (0 = mu).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--results-csv", default="results_qm9.csv")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = get_device(prefer_mps=not args.cpu) if not args.cpu else torch.device("cpu")
    print(f"device = {device}")

    data_path = Path(args.data_path) if args.data_path else default_prepared_path("qm9", target=args.target)
    prepared = load_prepared(data_path)
    train_loader, val_loader, test_loader = make_loaders(prepared, batch_size=args.batch_size)
    mean, std = prepared["mean"], prepared["std"]
    print(
        f"loaded prepared data from {data_path}: "
        f"target={prepared['target']} sizes={prepared['sizes']} "
        f"data_seed={prepared['data_seed']} mean={mean:.4f} std={std:.4f}"
    )

    result = run_experiment(
        config=args.config,
        loaders=(train_loader, val_loader, test_loader),
        task="regression",
        n_epochs=args.epochs,
        seed=args.seed,
        device=device,
        denorm_std=std,
    )

    out_row = {
        "config": result["config"],
        "seed": result["seed"],
        "data_seed": prepared["data_seed"],
        "target": prepared["target"],
        "epochs": args.epochs,
        "best_val_mae": result["best_val"],
        "test_mae": result["test_at_best"],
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
