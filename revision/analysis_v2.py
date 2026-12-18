#!/usr/bin/env python3
"""Family-level tables and paired statistics for the revision (PROTOCOL.md, Statistics)."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["recall@50", "recall_norm@50", "mrr_first", "mean_rr_all_positives", "map", "ndcg@50"]
BASELINE = "pfam_jaccard_max"
# Holm scope: Recall@50 comparisons of every learned or fused method with Pfam (max).
HOLM_SCOPE = [
    "setnet_pfam", "setnet_pfam_refmax", "ensemble", "fusion_raw_esm_pfam",
    "weighted_pfam_v6", "weighted_pfam_retrained", "setnet_seq", "setnet_seq_refmax",
    "setnet_seq_full", "setnet_seq_refmax_full", "setnet_pfam_full", "setnet_pfam_refmax_full", "ensemble_full",
]


def exact_signed_rank(delta: np.ndarray) -> tuple[float, float, int]:
    """Exact two-sided signed-rank test with zero differences dropped (as released)."""
    delta = delta[~np.isclose(delta, 0.0, atol=1e-12)]
    if len(delta) == 0:
        return 0.0, 1.0, 0
    ranks = rankdata(np.abs(delta), method="average")
    observed = min(float(ranks[delta > 0].sum()), float(ranks[delta < 0].sum()))
    count = 0
    for signs in itertools.product((-1, 1), repeat=len(delta)):
        signs = np.asarray(signs)
        statistic = min(float(ranks[signs > 0].sum()), float(ranks[signs < 0].sum()))
        count += statistic <= observed + 1e-12
    return observed, count / 2 ** len(delta), len(delta)


def load_family_means(run_dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for run_dir in run_dirs:
        for path in sorted(run_dir.glob("seed-*/query_results.csv")):
            frame = pd.read_csv(path)
            frame["seed"] = int(path.parent.name.split("-")[1])
            frames.append(frame)
    queries = pd.concat(frames, ignore_index=True)
    queries = queries.drop_duplicates(["seed", "method", "group_id", "draw"])
    per_seed = queries.groupby(["method", "seed", "group_id"])[METRICS].mean().reset_index()
    family = per_seed.groupby(["method", "group_id"])[METRICS].mean().reset_index()
    return family, per_seed


def bootstrap_mean_interval(values: np.ndarray, rng: np.random.Generator, samples: int) -> tuple[float, float]:
    means = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=[str(ROOT / "revision/runs/eval_v2")])
    parser.add_argument("--out", default=str(ROOT / "revision/results"))
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--baseline", default=BASELINE, help="method every other method is compared with")
    parser.add_argument("--methods", help="comma-separated subset of methods to keep (baseline always kept)")
    args = parser.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    family, per_seed = load_family_means([Path(item) for item in args.runs])
    if args.methods:
        keep = set(args.methods.split(",")) | {args.baseline}
        family, per_seed = family[family["method"].isin(keep)], per_seed[per_seed["method"].isin(keep)]
    if args.baseline not in set(family["method"]):
        raise ValueError(f"Baseline {args.baseline} not found in the runs")
    family.to_csv(output / "family_means.csv", index=False)
    per_seed.to_csv(output / "per_seed_family_means.csv", index=False)
    rng = np.random.default_rng(20260911)

    summary = []
    for method, frame in family.groupby("method"):
        for metric in METRICS:
            values = frame[metric].to_numpy()
            low, high = bootstrap_mean_interval(values, rng, args.samples)
            summary.append({"method": method, "metric": metric, "mean": values.mean(),
                            "ci_low": low, "ci_high": high, "families": len(values)})
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)

    wide = family.pivot(index="group_id", columns="method")
    comparisons = []
    for method in sorted(set(family["method"]) - {args.baseline}):
        for metric in METRICS:
            delta = (wide[(metric, method)] - wide[(metric, args.baseline)]).dropna().to_numpy()
            low, high = bootstrap_mean_interval(delta, rng, args.samples)
            statistic, p_value, nonzero = exact_signed_rank(delta)
            comparisons.append({
                "method": method, "metric": metric, "families": len(delta),
                "mean_delta": delta.mean(), "ci_low": low, "ci_high": high,
                "wins": int((delta > 1e-12).sum()), "ties": int(np.isclose(delta, 0, atol=1e-12).sum()),
                "losses": int((delta < -1e-12).sum()), "n_nonzero": nonzero,
                "p_exact": p_value, "min_attainable_p": min(1.0, 2 / 2 ** nonzero) if nonzero else 1.0,
                "signed_rank_statistic": statistic,
            })
    comparisons = pd.DataFrame(comparisons)
    # Holm applies only to the pre-specified family of comparisons with Pfam Jaccard (max).
    scope = (comparisons["metric"].eq("recall@50") & comparisons["method"].isin(HOLM_SCOPE)
             & (args.baseline == BASELINE))
    ordered = comparisons[scope].sort_values("p_exact")
    running, holm = 0.0, {}
    for rank, (index, row) in enumerate(ordered.iterrows()):
        running = max(running, min(1.0, row["p_exact"] * (len(ordered) - rank)))
        holm[index] = running
    comparisons["p_holm"] = [holm.get(index, np.nan) for index in comparisons.index]
    comparisons.to_csv(output / "paired_comparisons.csv", index=False)
    (output / "analysis_metadata.json").write_text(json.dumps({
        "runs": args.runs, "baseline": args.baseline, "methods": args.methods, "bootstrap_samples": args.samples,
        "holm_scope": sorted(set(ordered["method"])), "holm_metric": "recall@50",
        "families": int(family["group_id"].nunique()), "seeds": sorted(per_seed["seed"].unique().tolist()),
    }, indent=2))

    table = pd.DataFrame(summary).pivot(index="method", columns="metric", values="mean")[METRICS]
    print(table.round(4).to_string())
    print()
    view = comparisons[comparisons["metric"].isin(["recall@50", "mrr_first", "map"])]
    print(view[["method", "metric", "mean_delta", "ci_low", "ci_high", "wins", "ties", "losses",
                "p_exact", "min_attainable_p", "p_holm"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
