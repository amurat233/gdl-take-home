"""Preprocess QM9 and ChIRo datasets to prepared .pt files.

One self-describing file per prepared dataset under `data/processed/`:
    rs.pt, docking.pt, qm9_target0.pt, qm9_target1.pt, ...

Each file is a torch.save'd dict with metadata + splits (schema documented
at the top of data.py). Training scripts load these directly and error out
if they're missing — they never touch the raw data themselves.

Examples:
    # prepare everything with defaults (rs & docking with 5000/seed 0, qm9 target 0)
    uv run python prepare_data.py --all

    # prepare a single dataset with custom params
    uv run python prepare_data.py --dataset rs      --max-per-split 5000 --data-seed 0
    uv run python prepare_data.py --dataset docking --max-per-split 5000 --data-seed 0
    uv run python prepare_data.py --dataset qm9     --target 0 --data-seed 0

Pass `--max-per-split -1` to use all ChIRo rows. `--force` overwrites existing files.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data import (
    PROCESSED_DIR_DEFAULT,
    default_prepared_path,
    prepare_chiro,
    prepare_qm9,
)


def _prepare_chiro(task: str, args) -> Path:
    max_per_split = None if args.max_per_split < 0 else args.max_per_split
    out_path = Path(args.out_path) if args.out_path else default_prepared_path(
        task, processed_dir=args.processed_dir
    )
    print(f"[{task}] -> {out_path}")
    print(f"  raw_root={args.chiro_root}  max_per_split={max_per_split if max_per_split is not None else 'all'}  data_seed={args.data_seed}")
    return prepare_chiro(
        dataset=task,
        out_path=out_path,
        raw_root=args.chiro_root,
        processed_dir=args.processed_dir,
        max_per_split=max_per_split,
        data_seed=args.data_seed,
        force=args.force,
    )


def _prepare_qm9(args) -> Path:
    out_path = Path(args.out_path) if args.out_path else default_prepared_path(
        "qm9", target=args.target, processed_dir=args.processed_dir
    )
    print(f"[qm9 target={args.target}] -> {out_path}")
    print(f"  raw_root={args.qm9_root}  sizes={args.train_size}/{args.val_size}/{args.test_size}  data_seed={args.data_seed}")
    return prepare_qm9(
        out_path=out_path,
        raw_root=args.qm9_root,
        processed_dir=args.processed_dir,
        target=args.target,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        data_seed=args.data_seed,
        force=args.force,
    )


def main():
    parser = argparse.ArgumentParser(description="Preprocess QM9 + ChIRo datasets.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset", choices=["rs", "docking", "qm9"])
    mode.add_argument("--all", action="store_true",
                      help="Prepare rs, docking, and qm9 target 0 with defaults.")

    parser.add_argument("--data-seed", type=int, default=0,
                        help="Seed for the subsample / permutation RNG.")
    parser.add_argument("--force", action="store_true",
                        help="Rewrite prepared files even if they already exist.")
    parser.add_argument("--processed-dir", default=str(PROCESSED_DIR_DEFAULT),
                        help="Directory to write prepared .pt files.")
    parser.add_argument("--out-path", default=None,
                        help="Override full output path (single-dataset mode only).")

    # ChIRo-specific
    parser.add_argument("--max-per-split", type=int, default=5000,
                        help="ChIRo: rows per split (use -1 for all).")
    parser.add_argument("--chiro-root", default="data/ChiRo",
                        help="ChIRo: directory holding Adams et al. (2022) pickles.")

    # QM9-specific
    parser.add_argument("--target", type=int, default=0,
                        help="QM9: target column (0 = dipole moment mu).")
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--val-size",   type=int, default=1000)
    parser.add_argument("--test-size",  type=int, default=1000)
    parser.add_argument("--qm9-root",   default="data/QM9",
                        help="QM9: PyG root (auto-downloads on first use).")

    args = parser.parse_args()

    if args.all and args.out_path:
        parser.error("--out-path cannot be combined with --all")

    if args.all:
        _prepare_chiro("rs", args)
        _prepare_chiro("docking", args)
        _prepare_qm9(args)
    elif args.dataset in ("rs", "docking"):
        _prepare_chiro(args.dataset, args)
    else:  # qm9
        _prepare_qm9(args)
    print("done")


if __name__ == "__main__":
    main()
