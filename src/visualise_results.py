"""
Visualise results for the parity-vs-body-order geometric GNN study.

Produces a three-panel figure:
  - QM9 dipole moment   (regression, MAE, lower better)
  - ChIRo R/S           (binary accuracy, higher better)
  - ChIRo docking       (binary accuracy, higher better)

For each config we show:
  - bar:     seed-averaged mean
  - dots:    individual seed runs
  - dashed:  chance level (0.5) on classification panels

Config ordering places parity-off immediately left of parity-on at
matched body order, so the parity contrast is visually adjacent.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# Config order & labels
# ---------------------------------------------------------------
CONFIG_ORDER = [
    "body_2_parity_off",   # distances only
    "body_4_parity_off",   # unsigned volume  |chi|
    "body_4_parity_on",    # signed volume     chi
    "body_n_parity_off",   # LRF averaged over all 8 sign-flip frames
    "body_n_parity_on",    # LRF averaged over 4 right-handed frames
]

LABELS = [
    "Distances\n2-body",
    r"$|\chi|$" + "\n4-body",
    r"$\chi$"   + "\n4-body",
    "LRF-8\n$n$-body",
    "LRF-4\n$n$-body",
]

# Paul Tol colourblind-safe palette
C_BASE = "#999999"   # 2-body baseline (no parity counterpart)
C_OFF  = "#4477AA"   # parity-off  (O(3)-invariant, chirality-blind)
C_ON   = "#CC6677"   # parity-on   (SO(3)-invariant, chirality-sensitive)
COLORS = [C_BASE, C_OFF, C_ON, C_OFF, C_ON]


# ---------------------------------------------------------------
# Panel helper
# ---------------------------------------------------------------
def panel(ax, df, metric, *, title, ylabel, ylim=None, chance=None):
    x = np.arange(len(CONFIG_ORDER))

    means = [df.loc[df["config"] == c, metric].mean() for c in CONFIG_ORDER]
    ax.bar(
        x, means, color=COLORS, alpha=0.80,
        edgecolor="black", linewidth=0.7, width=0.65,
    )

    # Individual seed points centred on the bar — no horizontal jitter
    # (x-position must not encode anything meaningful).
    for i, cfg in enumerate(CONFIG_ORDER):
        vals = df.loc[df["config"] == cfg, metric].values
        ax.scatter(
            np.full_like(vals, i, dtype=float), vals,
            color="black", s=26, zorder=3,
            edgecolor="white", linewidth=0.7, alpha=0.85,
        )

    if chance is not None:
        ax.axhline(
            chance, ls="--", lw=1, color="red", alpha=0.6,
            label=f"chance ({chance:.2f})",
        )
        ax.legend(loc="upper left", fontsize=8, frameon=False)

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="y", ls=":", alpha=0.35)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main(qm9_path="results_qm9.csv",
         chiro_path="results_chiro.csv",
         out_stem="results_figure"):
    qm9   = pd.read_csv(qm9_path)
    chiro = pd.read_csv(chiro_path)
    rs    = chiro[chiro["task"] == "rs"]
    dock  = chiro[chiro["task"] == "docking"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

    panel(
        axes[0], qm9, "test_mae",
        title="QM9 (dipole moment)",
        ylabel="Test MAE (lower better)",
        ylim=(0.70, 0.95),
    )
    panel(
        axes[1], rs, "test_acc",
        title="ChIRo R/S classification",
        ylabel="Test accuracy (higher better)",
        ylim=(0.45, 1.00),
        chance=0.5,
    )
    panel(
        axes[2], dock, "test_at_best",
        title="ChIRo docking",
        ylabel="Test accuracy (higher better)",
        ylim=(0.40, 0.65),
        chance=0.5,
    )

    plt.tight_layout()

    # Shared parity legend at bottom
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=C_BASE, edgecolor="black", lw=0.7,
              label="2-body baseline"),
        Patch(facecolor=C_OFF,  edgecolor="black", lw=0.7,
              label=r"Parity-off  ($O(3)$-invariant, chirality-blind)"),
        Patch(facecolor=C_ON,   edgecolor="black", lw=0.7,
              label=r"Parity-on  ($SO(3)$-invariant, chirality-sensitive)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.02),
    )
    plt.subplots_adjust(bottom=0.18)

    out = Path(out_stem)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=300)
    print(f"Saved {out.with_suffix('.pdf')} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
