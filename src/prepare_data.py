"""Preprocess QM9 and ChIRo into prepared .pt files."""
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
    )


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset", choices=["rs", "docking", "qm9"])
    mode.add_argument("--all", action="store_true")

    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--processed-dir", default=str(PROCESSED_DIR_DEFAULT))
    parser.add_argument("--out-path", default=None)

    parser.add_argument("--max-per-split", type=int, default=5000,
                        help="ChIRo rows per split (-1 for all).")
    parser.add_argument("--chiro-root", default="data/ChiRo")

    parser.add_argument("--target", type=int, default=0,
                        help="QM9 target column (0 = dipole moment mu).")
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--val-size",   type=int, default=1000)
    parser.add_argument("--test-size",  type=int, default=1000)
    parser.add_argument("--qm9-root",   default="data/QM9")

    args = parser.parse_args()

    if args.all:
        _prepare_chiro("rs", args)
        _prepare_chiro("docking", args)
        _prepare_qm9(args)
    elif args.dataset in ("rs", "docking"):
        _prepare_chiro(args.dataset, args)
    else:
        _prepare_qm9(args)
    print("done")


if __name__ == "__main__":
    main()
