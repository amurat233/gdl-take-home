"""Batch experiment runner with CSV-based resume."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import torch

from data import default_prepared_path, load_prepared, make_loaders
from device import get_device
from train import MODEL_CONFIGS, accuracy, roc_auc, run_experiment


_QM9_DEFAULTS = dict(seed=0, epochs=100, target=0, batch_size=32, data_path=None)
_CHIRO_DEFAULTS = dict(seed=0, epochs=50, batch_size=32, data_path=None)

_QM9_FIELDS = ["config", "seed", "data_seed", "target", "epochs",
               "best_val_mae", "test_mae", "n_params"]
_CHIRO_FIELDS = ["task", "config", "seed", "data_seed", "max_per_split", "epochs",
                 "best_val", "test_at_best", "test_acc", "test_auc", "n_params"]

_QM9_KEY_COLS = ["config", "seed", "target", "epochs"]
_CHIRO_KEY_COLS = ["task", "config", "seed", "epochs"]


def _with_defaults(spec: dict) -> dict:
    task = spec.get("task")
    if task == "qm9":
        defaults = _QM9_DEFAULTS
    elif task in ("rs", "docking"):
        defaults = _CHIRO_DEFAULTS
    else:
        raise ValueError(task)
    out = dict(defaults)
    out.update(spec)
    if out["config"] not in MODEL_CONFIGS:
        raise ValueError(out["config"])
    return out


def _coerce(v):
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


def _run_qm9(spec: dict, device: torch.device, csv_path: Path) -> None:
    data_path = Path(spec["data_path"]) if spec.get("data_path") else default_prepared_path(
        "qm9", target=spec["target"]
    )
    prepared = load_prepared(data_path)
    train_loader, val_loader, test_loader = make_loaders(prepared, batch_size=spec["batch_size"])
    mean, std = prepared["mean"], prepared["std"]
    print(
        f"  loaded QM9 target={prepared['target']} sizes={prepared['sizes']} "
        f"data_seed={prepared['data_seed']} mean={mean:.4f} std={std:.4f}"
    )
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
        "data_seed": prepared["data_seed"],
        "target": prepared["target"],
        "epochs": spec["epochs"],
        "best_val_mae": result["best_val"],
        "test_mae": result["test_at_best"],
        "n_params": result["n_params"],
    }, _QM9_FIELDS)


def _run_chiro(spec: dict, device: torch.device, csv_path: Path) -> None:
    data_path = Path(spec["data_path"]) if spec.get("data_path") else default_prepared_path(spec["task"])
    prepared = load_prepared(data_path)
    train_loader, val_loader, test_loader = make_loaders(prepared, batch_size=spec["batch_size"])
    mean, std = prepared["mean"], prepared["std"]
    task = "classification" if spec["task"] == "rs" else "ranking"
    print(
        f"  loaded {spec['task']} from {data_path}: sizes={prepared['sizes']} "
        f"data_seed={prepared['data_seed']} max_per_split={prepared['max_per_split']}"
    )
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
        "data_seed": prepared["data_seed"],
        "max_per_split": prepared["max_per_split"],
        "epochs": spec["epochs"],
        "best_val": result["best_val"],
        "test_at_best": result["test_at_best"],
        "test_acc": test_acc,
        "test_auc": test_auc,
        "n_params": result["n_params"],
    }, _CHIRO_FIELDS)


def run_sweep(
    experiments: Iterable[dict],
    *,
    results_dir: str | Path = ".",
    device: torch.device | None = None,
    cpu: bool = False,
) -> None:
    """Run a list of experiment specs end-to-end with resume from CSV."""
    device = torch.device("cpu") if cpu else (device or get_device())
    print(f"sweep device = {device}")

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    qm9_csv = results_dir / "results_qm9.csv"
    chiro_csv = results_dir / "results_chiro.csv"

    qm9_done = _read_done(qm9_csv, _QM9_KEY_COLS)
    chiro_done = _read_done(chiro_csv, _CHIRO_KEY_COLS)

    specs = [_with_defaults(s) for s in experiments]
    for i, spec in enumerate(specs, 1):
        if spec["task"] == "qm9":
            key = _key(spec, _QM9_KEY_COLS); done = qm9_done; csv_path = qm9_csv
        else:
            key = _key(spec, _CHIRO_KEY_COLS); done = chiro_done; csv_path = chiro_csv

        if key in done:
            print(f"Skipping {spec['config']}, already in {csv_path}")
            continue

        print(f"\n=== [{i}/{len(specs)}] {spec['task']} {spec['config']} seed={spec['seed']} ===")
        if spec["task"] == "qm9":
            _run_qm9(spec, device, qm9_csv)
        else:
            _run_chiro(spec, device, chiro_csv)
        done.add(key)


def grid(task: str, configs: Iterable[str], seeds: Iterable[int],
         **fixed) -> list[dict]:
    return [
        {"task": task, "config": c, "seed": s, **fixed}
        for c in configs for s in seeds
    ]


# 5 configs x 3 seeds x 3 tasks = 45 runs.
REPORT_CONFIGS = list(MODEL_CONFIGS)
REPORT_SEEDS = [0, 1, 2]

REPORT_EXPERIMENTS: list[dict] = (
    grid("qm9",     REPORT_CONFIGS, REPORT_SEEDS, epochs=100, target=0)
    + grid("rs",      REPORT_CONFIGS, REPORT_SEEDS, epochs=50)
    + grid("docking", REPORT_CONFIGS, REPORT_SEEDS, epochs=50)
)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=".")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    print(f"running {len(REPORT_EXPERIMENTS)} experiments")
    run_sweep(
        REPORT_EXPERIMENTS,
        results_dir=args.results_dir,
        cpu=args.cpu,
    )
