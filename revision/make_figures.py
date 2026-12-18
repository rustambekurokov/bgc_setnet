#!/usr/bin/env python3
"""Per-family paired differences from Pfam Jaccard (max), one row per method.

Replaces the two submitted figures that repeated Table 1. Grey dots are the 16
family-level differences; black marks are the mean and its 95% paired
bootstrap interval from analysis_v2 (paired_comparisons.csv).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from make_tables import GROUPS, NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANELS = [("recall@50", r"$\Delta$ Recall@50 vs. Pfam Jaccard"), ("mrr_first", r"$\Delta$ MRR vs. Pfam Jaccard")]
INK, MUTED, GRID = "#1f1f1f", "#8a8a8a", "#d9d9d9"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "revision/results"))
    parser.add_argument("--out", default=str(ROOT / "tmlr_revision/figures/fig_paired_deltas.pdf"))
    args = parser.parse_args()
    results = Path(args.results)
    family = pd.read_csv(results / "family_means.csv")
    paired = pd.read_csv(results / "paired_comparisons.csv")
    present = set(family["method"])
    methods = [m for _, group in GROUPS for m in group if m in present and m != "pfam_jaccard_max"]
    wide = {metric: family.pivot(index="group_id", columns="method", values=metric) for metric, _ in PANELS}

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, len(PANELS), figsize=(6.5, 0.28 * len(methods) + 0.9), sharey=True)
    rng = np.random.default_rng(0)
    for axis, (metric, title) in zip(axes, PANELS):
        for row, method in enumerate(methods):
            delta = (wide[metric][method] - wide[metric]["pfam_jaccard_max"]).dropna().to_numpy()
            jitter = rng.uniform(-0.18, 0.18, size=len(delta))
            axis.scatter(delta, row + jitter, s=9, color=MUTED, alpha=0.8, linewidths=0, zorder=2)
            stats = paired[(paired["method"] == method) & (paired["metric"] == metric)].iloc[0]
            axis.plot([stats.ci_low, stats.ci_high], [row, row], color=INK, linewidth=2, solid_capstyle="round", zorder=3)
            axis.scatter([stats.mean_delta], [row], s=22, marker="D", color=INK, zorder=4)
        axis.axvline(0, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
        axis.set_xlabel(title)
        axis.grid(axis="x", color=GRID, linewidth=0.5)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([NAMES[m] for m in methods])
    axes[0].invert_yaxis()
    figure.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, bbox_inches="tight")
    figure.savefig(Path(args.out).with_suffix(".png"), dpi=150, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
