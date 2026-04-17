"""Batch experiment runner with CSV-based resume.

Wraps run_experiment to drive multi-experiment sweeps from a single
Python list. Designed for Colab: idempotent — re-running the same
sweep skips rows already present in the results CSV, so a session
disconnect just means re-running the cell.

Output schemas (compatible with run_qm9.py / run_chiro.py):
  results_qm9.csv  : config, seed, target, epochs, best_val_mae, test_mae, n_params
  results_chiro.csv: task, config, seed, epochs, max_per_split,
                     best_val, test_at_best, test_acc, test_auc, n_params

Each experiment dict requires `task` ('qm9' | 'rs' | 'docking') and
`config` (one of MODEL_CONFIGS); the other keys default to the same
values the standalone CLIs use.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import torch

from data import load_chiro_docking, load_chiro_rs, load_qm9_split
from device import get_device
from train import MODEL_CONFIGS, accuracy, roc_auc, run_experiment


_QM9_DEFAULTS = dict(seed=0, epochs=100, target=0, batch_size=32)
_CHIRO_DEFAULTS = dict(seed=0, epochs=50, max_per_split=5000, batch_size=32)

_QM9_FIELDS = ["config", "seed", "target", "epochs",
               "best_val_mae", "test_mae", "n_params"]
_CHIRO_FIELDS = ["task", "config", "seed", "epochs", "max_per_split",
                 "best_val", "test_at_best", "test_acc", "test_auc", "n_params"]

_QM9_KEY_COLS = ["config", "seed", "target", "epochs"]
_CHIRO_KEY_COLS = ["task", "config", "seed", "epochs", "max_per_split"]


# ---------------------------------------------------------------------------
# Spec normalisation + CSV resume
# ---------------------------------------------------------------------------

def _with_defaults(spec: dict) -> dict:
    task = spec.get("task")
    if task == "qm9":
        defaults = _QM9_DEFAULTS
    elif task in ("rs", "docking"):
        defaults = _CHIRO_DEFAULTS
    else:
        raise ValueError(f"unknown task {task!r}; expected qm9, rs, or docking")
    out = dict(defaults)
    out.update(spec)
    if out["config"] not in MODEL_CONFIGS:
        raise ValueError(
            f"unknown config {out['config']!r}; choices: {list(MODEL_CONFIGS)}"
        )
    return out


def _coerce(v):
    """Cast CSV string ints back to int so tuple keys compare equal."""
    try:
        return int(v)
    except (ValueError, TypeError):
        return v


def _read_done(path: Path, key_cols: list[str]) -> set[tuple]:
    if not path.exists():
        return set()
    done: set[tuple] = set()
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                done.add(tuple(_coerce(row[c]) for c in key_cols))
            except KeyError:
                continue
    return done


def _key(spec: dict, cols: list[str]) -> tuple:
    return tuple(_coerce(spec[c]) for c in cols)


def _append_row(path: Path, row: dict, fieldnames: list[str]) -> None:
    new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Per-task runners
# ---------------------------------------------------------------------------

def _run_qm9(spec: dict, root: str, device: torch.device, csv_path: Path) -> None:
    train_loader, val_loader, test_loader, mean, std = load_qm9_split(
        root=root,
        target_idx=spec["target"],
        batch_size=spec["batch_size"],
        seed=spec["seed"],
    )
    print(f"  QM9 target={spec['target']} mean={mean:.4f} std={std:.4f}")
    result = run_experiment(
        config=spec["config"],
        loaders=(train_loader, val_loader, test_loader),
        task="regression",
        n_epochs=spec["epochs"],
        seed=spec["seed"],
        device=device,
        denorm_std=std,
    )
    _append_row(csv_path, {
        "config": result["config"],
        "seed": result["seed"],
        "target": spec["target"],
        "epochs": spec["epochs"],
        "best_val_mae": result["best_val"],
        "test_mae": result["test_at_best"],
        "n_params": result["n_params"],
    }, _QM9_FIELDS)


def _run_chiro(spec: dict, root: str, device: torch.device, csv_path: Path) -> None:
    max_per_split = None if spec["max_per_split"] < 0 else spec["max_per_split"]
    if spec["task"] == "rs":
        loaders = load_chiro_rs(
            root=root, batch_size=spec["batch_size"],
            max_per_split=max_per_split, seed=spec["seed"],
        )
        task = "classification"
    else:
        loaders = load_chiro_docking(
            root=root, batch_size=spec["batch_size"],
            max_per_split=max_per_split, seed=spec["seed"],
        )
        task = "ranking"
    train_loader, val_loader, test_loader, mean, std = loaders
    if spec["task"] == "docking":
        print(f"  docking mean={mean:.4f} std={std:.4f} (z-scored)")

    result = run_experiment(
        config=spec["config"],
        loaders=(train_loader, val_loader, test_loader),
        task=task,
        n_epochs=spec["epochs"],
        seed=spec["seed"],
        device=device,
    )

    test_acc: float | str = ""
    test_auc: float | str = ""
    if spec["task"] == "rs":
        from models import MPNNModel
        cfg = MODEL_CONFIGS[spec["config"]]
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
        test_acc = accuracy(pred, true.long())
        test_auc = roc_auc(torch.sigmoid(pred), true.long())

    _append_row(csv_path, {
        "task": spec["task"],
        "config": result["config"],
        "seed": result["seed"],
        "epochs": spec["epochs"],
        "max_per_split": spec["max_per_split"],
        "best_val": result["best_val"],
        "test_at_best": result["test_at_best"],
        "test_acc": test_acc,
        "test_auc": test_auc,
        "n_params": result["n_params"],
    }, _CHIRO_FIELDS)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_sweep(
    experiments: Iterable[dict],
    *,
    results_dir: str | Path = ".",
    qm9_root: str | Path = "data/QM9",
    chiro_root: str | Path = "data/ChiRo",
    device: torch.device | None = None,
    cpu: bool = False,
) -> None:
    """Run a list of experiment specs end-to-end with resume from CSV.

    Each spec is a dict with at minimum:
        task   : 'qm9' | 'rs' | 'docking'
        config : one of train.MODEL_CONFIGS

    Optional keys (defaulted per task):
        seed, epochs, batch_size,
        target        (QM9 only; QM9 column index, default 0 = mu),
        max_per_split (ChIRo only; -1 for all rows).

    Args:
        experiments: iterable of spec dicts.
        results_dir: where results_qm9.csv / results_chiro.csv live. On
            Colab, point this at a Drive folder so rows survive disconnects.
        qm9_root: data dir for PyG's QM9 (auto-downloads on first use).
        chiro_root: data dir holding the Adams et al. (2022) pickled splits.
        device: explicit torch.device, or None to auto-pick MPS/CUDA/CPU.
        cpu: force CPU (overrides device).
    """
    device = torch.device("cpu") if cpu else (device or get_device())
    print(f"sweep device = {device}")

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    qm9_csv = results_dir / "results_qm9.csv"
    chiro_csv = results_dir / "results_chiro.csv"

    qm9_done = _read_done(qm9_csv, _QM9_KEY_COLS)
    chiro_done = _read_done(chiro_csv, _CHIRO_KEY_COLS)
    print(f"resume: {len(qm9_done)} QM9 row(s) + {len(chiro_done)} ChIRo row(s) "
          f"already in {results_dir}")

    specs = [_with_defaults(s) for s in experiments]
    n_total = len(specs)
    n_run = 0
    n_skip = 0
    for i, spec in enumerate(specs, 1):
        if spec["task"] == "qm9":
            key = _key(spec, _QM9_KEY_COLS); done = qm9_done; csv_path = qm9_csv
        else:
            key = _key(spec, _CHIRO_KEY_COLS); done = chiro_done; csv_path = chiro_csv

        tag = f"[{i}/{n_total}] {spec['task']} {spec['config']} seed={spec['seed']}"
        if key in done:
            print(f"SKIP {tag} (in CSV)")
            n_skip += 1
            continue

        print(f"\n=== {tag} ===")
        if spec["task"] == "qm9":
            _run_qm9(spec, str(qm9_root), device, qm9_csv)
        else:
            _run_chiro(spec, str(chiro_root), device, chiro_csv)
        done.add(key)
        n_run += 1

    print(f"\nsweep done: ran {n_run}, skipped {n_skip}, total {n_total}")
    print(f"results -> {results_dir}")


# Convenience grid builder: cross product of configs x seeds for one task.
def grid(task: str, configs: Iterable[str], seeds: Iterable[int],
         **fixed) -> list[dict]:
    """Build [{task, config, seed, **fixed}, ...] for the cross product."""
    return [
        {"task": task, "config": c, "seed": s, **fixed}
        for c in configs for s in seeds
    ]


# ---------------------------------------------------------------------------
# Report sweep: every experiment defined in report.md
# ---------------------------------------------------------------------------
#
# Per Section 4.4: 5 configs (all of MODEL_CONFIGS) x 3 seeds x 3 tasks.
# QM9 = 100 epochs on target 0 (dipole moment mu); ChIRo R/S and docking
# = 50 epochs with max_per_split = 5000. Total = 45 experiments.

REPORT_CONFIGS = list(MODEL_CONFIGS)
REPORT_SEEDS = [0, 1, 2]

REPORT_EXPERIMENTS: list[dict] = (
    grid("qm9",     REPORT_CONFIGS, REPORT_SEEDS, epochs=100, target=0)
    + grid("rs",      REPORT_CONFIGS, REPORT_SEEDS, epochs=50,  max_per_split=5000)
    + grid("docking", REPORT_CONFIGS, REPORT_SEEDS, epochs=50,  max_per_split=5000)
)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run every experiment defined in report.md (45 runs total). "
                    "Resumable: re-running skips rows already in results_*.csv."
    )
    parser.add_argument("--results-dir", default=".",
                        help="Directory for results_qm9.csv / results_chiro.csv "
                             "(point at Google Drive on Colab).")
    parser.add_argument("--qm9-root", default="data/QM9")
    parser.add_argument("--chiro-root", default="data/ChiRo")
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    args = parser.parse_args()

    print(f"running {len(REPORT_EXPERIMENTS)} experiments "
          f"(5 configs x 3 seeds x 3 tasks)")
    run_sweep(
        REPORT_EXPERIMENTS,
        results_dir=args.results_dir,
        qm9_root=args.qm9_root,
        chiro_root=args.chiro_root,
        cpu=args.cpu,
    )
