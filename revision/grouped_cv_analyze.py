#!/usr/bin/env python3
"""Aggregate grouped-CV query outputs and report ceiling/challenge strata."""

from __future__ import annotations

import argparse
import itertools
import math
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
METRICS = ["recall@50", "recall_norm@50", "mrr_first", "mean_rr_all_positives", "map", "ndcg@50"]


def signed_rank_test(values: np.ndarray) -> tuple[float, int, str]:
    values = values[~np.isclose(values, 0.0, atol=1e-12)]
    if not len(values):
        return 1.0, 0, "none"
    ranks = rankdata(np.abs(values), method="average")
    if len(values) <= 20:
        observed = min(float(ranks[values > 0].sum()), float(ranks[values < 0].sum()))
        count = 0
        for signs in itertools.product((-1, 1), repeat=len(values)):
            signs = np.asarray(signs)
            statistic = min(float(ranks[signs > 0].sum()), float(ranks[signs < 0].sum()))
            count += statistic <= observed + 1e-12
        return count / 2 ** len(values), len(values), "exact_enumeration"
    w_plus = float(ranks[values > 0].sum())
    n = len(values)
    mean = n * (n + 1) / 4
    _, tie_counts = np.unique(np.abs(values), return_counts=True)
    variance = n * (n + 1) * (2 * n + 1) / 24 - np.sum(tie_counts**3 - tie_counts) / 48
    z = (w_plus - mean) / np.sqrt(variance)
    p = math.erfc(abs(z) / np.sqrt(2))
    return float(p), n, "normal_approximation_tie_corrected"


def holm_step_down(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in input order."""
    p_values = np.asarray(p_values, dtype=float)
    if p_values.size == 0:
        return p_values.copy()
    order = np.argsort(p_values, kind="mergesort")
    sorted_p = np.clip(p_values[order], 0.0, 1.0)
    factors = sorted_p.size - np.arange(sorted_p.size)
    adjusted_sorted = np.maximum.accumulate(factors * sorted_p)
    adjusted = np.empty_like(sorted_p)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def interval(values: np.ndarray, rng: np.random.Generator, samples: int) -> tuple[float, float]:
    means = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "revision/grouped_cv/runs")
    parser.add_argument("--manifests", type=Path, default=ROOT / "revision/grouped_cv/manifests")
    parser.add_argument("--output", type=Path, default=ROOT / "revision/grouped_cv/results")
    parser.add_argument("--baseline", default="pfam_jaccard_max")
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    frames = []
    for path in sorted(args.runs.glob("fold-*/evaluation/seed-*/query_results.csv")):
        frame = pd.read_csv(path)
        frame["fold"] = int(path.parts[-4].split("-")[1])
        frame["seed"] = int(path.parent.name.split("-")[1])
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No grouped-CV query_results.csv files found")
    queries = pd.concat(frames, ignore_index=True)
    duplicates = queries.duplicated(["fold", "seed", "method", "group_id", "draw"])
    if duplicates.any():
        raise ValueError("Duplicate fold/seed/method/family/draw results")
    census = pd.read_csv(args.manifests / "family_census.csv")
    annotations = census.set_index("group_id")[[
        "domain_divergent_challenge", "n_relevant_after_four_references",
        "theoretical_recall_at_50_ceiling",
    ]]
    queries = queries.join(annotations, on="group_id", validate="many_to_one")

    per_seed = queries.groupby(["method", "seed", "group_id"], as_index=False)[METRICS].mean()
    family = per_seed.groupby(["method", "group_id"], as_index=False)[METRICS].mean()
    family = family.join(annotations, on="group_id", validate="many_to_one")
    baseline = family[family["method"].eq(args.baseline)].set_index("group_id")
    if baseline.empty:
        raise ValueError(f"Missing baseline: {args.baseline}")
    baseline["pfam_reaches_ceiling"] = np.isclose(
        baseline["recall@50"], baseline["theoretical_recall_at_50_ceiling"], atol=1e-12
    )
    ceiling_map = baseline["pfam_reaches_ceiling"].to_dict()
    family["pfam_reaches_ceiling"] = family["group_id"].map(ceiling_map)
    family["stratum"] = "all"
    family.to_csv(args.output / "family_means.csv", index=False)
    per_seed.to_csv(args.output / "per_seed_family_means.csv", index=False)

    rng = np.random.default_rng(20260923)
    summary_rows = []
    comparison_rows = []
    strata = {
        "all": family["group_id"].notna(),
        "domain_divergent": family["domain_divergent_challenge"].eq(True),
        "pfam_non_ceiling": family["pfam_reaches_ceiling"].eq(False),
        "pfam_ceiling": family["pfam_reaches_ceiling"].eq(True),
    }
    for stratum, mask in strata.items():
        subset = family[mask]
        wide = subset.pivot(index="group_id", columns="method", values=METRICS)
        for method, method_frame in subset.groupby("method"):
            for metric in METRICS:
                values = method_frame[metric].to_numpy()
                low, high = interval(values, rng, args.bootstrap_samples)
                summary_rows.append({
                    "stratum": stratum, "method": method, "metric": metric,
                    "families": len(values), "mean": values.mean(), "ci_low": low, "ci_high": high,
                })
        for method in sorted(set(subset["method"]) - {args.baseline}):
            for metric in METRICS:
                delta = (wide[(metric, method)] - wide[(metric, args.baseline)]).dropna().to_numpy()
                low, high = interval(delta, rng, args.bootstrap_samples)
                p_value, nonzero, p_method = signed_rank_test(delta)
                comparison_rows.append({
                    "stratum": stratum, "method": method, "metric": metric,
                    "families": len(delta), "mean_delta": delta.mean(), "ci_low": low,
                    "ci_high": high, "wins": int((delta > 1e-12).sum()),
                    "ties": int(np.isclose(delta, 0, atol=1e-12).sum()),
                    "losses": int((delta < -1e-12).sum()), "n_nonzero": nonzero,
                    "p_value": p_value,
                    "p_method": p_method,
                    "holm_scope": "all strata \u00d7 methods \u00d7 metrics in paired_by_stratum.csv",
                    "min_attainable_p": min(1.0, 2 / 2 ** nonzero) if nonzero else 1.0,
                })
    pd.DataFrame(summary_rows).to_csv(args.output / "summary_by_stratum.csv", index=False)
    comparison_frame = pd.DataFrame(comparison_rows)
    if not comparison_frame.empty:
        comparison_frame["p_value_holm"] = holm_step_down(comparison_frame["p_value"].to_numpy())
    comparison_frame.to_csv(args.output / "paired_by_stratum.csv", index=False)
    ceiling = baseline.reset_index()[[
        "group_id", "recall@50", "theoretical_recall_at_50_ceiling", "pfam_reaches_ceiling",
        "domain_divergent_challenge",
    ]]
    ceiling["room_above_pfam"] = (
        ceiling["theoretical_recall_at_50_ceiling"] - ceiling["recall@50"]
    )
    ceiling.to_csv(args.output / "ceiling_diagnostics.csv", index=False)
    metadata = {
        "families_evaluated": int(family["group_id"].nunique()),
        "methods": sorted(family["method"].unique()),
        "seeds": sorted(int(value) for value in per_seed["seed"].unique()),
        "pfam_ceiling_families": int(ceiling["pfam_reaches_ceiling"].sum()),
        "pfam_non_ceiling_families": int((~ceiling["pfam_reaches_ceiling"]).sum()),
        "domain_divergent_families": int(ceiling["domain_divergent_challenge"].sum()),
        "bootstrap_samples": args.bootstrap_samples,
        "unit_of_inference": "family after averaging draws within seed and then seeds",
        "fixed_submission_test_preserved": True,
        "holm_scope": "all strata \u00d7 methods \u00d7 metrics in paired_by_stratum.csv",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
