"""Top-level entry point for QM9 experiments.

Example:
    uv run python run_qm9.py --config body_2_parity_off --seed 0 --epochs 100
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from data import load_qm9_split
from device import get_device
from train import MODEL_CONFIGS, run_experiment


def main():
    parser = argparse.ArgumentParser(description="QM9 dipole-moment experiments.")
    parser.add_argument("--config", choices=list(MODEL_CONFIGS), required=True,
                        help="One of: " + ", ".join(MODEL_CONFIGS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--target", type=int, default=0,
                        help="QM9 target column (0 = dipole moment mu).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--root", default="data/QM9")
    parser.add_argument("--results-csv", default="results_qm9.csv")
    parser.add_argument("--cpu", action="store_true", help="Force CPU (skip MPS/CUDA).")
    args = parser.parse_args()

    device = get_device(prefer_mps=not args.cpu) if not args.cpu else __import__("torch").device("cpu")
    print(f"device = {device}")

    train_loader, val_loader, test_loader, mean, std = load_qm9_split(
        root=args.root,
        target_idx=args.target,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(f"QM9 target={args.target} mean={mean:.4f} std={std:.4f}")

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
        "target": args.target,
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
