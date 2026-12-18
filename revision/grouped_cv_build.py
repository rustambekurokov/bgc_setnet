#!/usr/bin/env python3
"""Build a locked seven-fold family-disjoint evaluation campaign.

The submitted 16-family test split is never modified.  This script reads that
frozen manifest and writes new versioned manifests under ``revision/``.
Families, not individual BGCs, are the allocation unit.  Seven folds preserve
the original 70/15/15 proportions closely: five buckets train, one validates,
and one tests; the validation bucket rotates with the test bucket.

The domain-divergent challenge rule is fixed before any cross-validation model
output is inspected.  Its threshold is the lower quartile of median within-
family Pfam Jaccard among eligible families in the original train+validation
splits.  This is a development-calibrated feature rule, not an independent
biological label and not a replacement for the requested external benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT = ROOT / "hf_release/source/data/manifests/silver_split.csv"
DEFAULT_ATLAS = ROOT / "community_atlas.csv"
DEFAULT_OUTPUT = ROOT / "revision/grouped_cv/manifests"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pfam_sets(atlas_path: Path) -> dict[str, set[str]]:
    atlas = pd.read_csv(atlas_path, usecols=["bgc_id", "pfam_ids"])
    if atlas["bgc_id"].duplicated().any():
        raise ValueError("Atlas contains duplicate BGC identifiers")
    return {
        str(row.bgc_id): (
            {token for token in str(row.pfam_ids).split(";") if token}
            if pd.notna(row.pfam_ids)
            else set()
        )
        for row in atlas.itertuples(index=False)
    }


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def family_census(
    assignments: pd.DataFrame,
    domains: dict[str, set[str]],
    reference_size: int,
    cutoff: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for group_id, frame in assignments.groupby("group_id", sort=True):
        members = sorted(frame["bgc_id"].astype(str).unique())
        missing = [identifier for identifier in members if identifier not in domains]
        if missing:
            raise ValueError(f"{group_id}: BGCs missing from atlas: {missing[:5]}")
        pairwise = [
            jaccard(domains[members[left]], domains[members[right]])
            for left in range(len(members))
            for right in range(left + 1, len(members))
        ]
        relevant = len(members) - reference_size
        eligible = relevant > 0
        theoretical_ceiling = (
            min(cutoff, relevant) / relevant if eligible else float("nan")
        )
        rows.append(
            {
                "group_id": str(group_id),
                "original_split": str(frame["split"].iloc[0]),
                "n_bgcs": len(members),
                "n_relevant_after_four_references": max(0, relevant),
                "eligible_for_retrieval": eligible,
                "theoretical_recall_at_50_ceiling": theoretical_ceiling,
                "pairwise_pfam_comparisons": len(pairwise),
                "median_within_family_pfam_jaccard": float(np.median(pairwise)),
                "mean_within_family_pfam_jaccard": float(np.mean(pairwise)),
                "minimum_within_family_pfam_jaccard": float(np.min(pairwise)),
            }
        )
    return pd.DataFrame(rows).sort_values("group_id").reset_index(drop=True)


def _tie_key(group_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).hexdigest()


def balanced_buckets(census: pd.DataFrame, folds: int, seed: int) -> pd.DataFrame:
    """Allocate eligible and ineligible families separately with fixed quotas."""
    if census["group_id"].duplicated().any():
        raise ValueError("Census must contain one row per family")
    buckets = [
        {"total_bgcs": 0, "eligible": 0, "ineligible": 0, "groups": []}
        for _ in range(folds)
    ]
    assignment: dict[str, int] = {}
    for eligible, quota_name in ((True, "eligible"), (False, "ineligible")):
        subset = census[census["eligible_for_retrieval"].eq(eligible)].copy()
        if len(subset) % folds:
            raise ValueError(
                f"{len(subset)} {quota_name} families cannot be divided equally over {folds} folds"
            )
        quota = len(subset) // folds
        subset["tie_key"] = subset["group_id"].map(lambda value: _tie_key(str(value), seed))
        subset = subset.sort_values(
            ["n_bgcs", "tie_key", "group_id"], ascending=[False, True, True]
        )
        for row in subset.itertuples(index=False):
            candidates = [index for index, bucket in enumerate(buckets) if bucket[quota_name] < quota]
            chosen = min(
                candidates,
                key=lambda index: (
                    buckets[index]["total_bgcs"],
                    len(buckets[index]["groups"]),
                    index,
                ),
            )
            assignment[str(row.group_id)] = chosen
            buckets[chosen]["groups"].append(str(row.group_id))
            buckets[chosen]["total_bgcs"] += int(row.n_bgcs)
            buckets[chosen][quota_name] += 1
    result = census[["group_id", "n_bgcs", "eligible_for_retrieval"]].copy()
    result["bucket"] = result["group_id"].map(assignment).astype(int)
    return result.sort_values(["bucket", "group_id"]).reset_index(drop=True)


def build_fold_manifest(
    frozen: pd.DataFrame, allocation: pd.DataFrame, fold: int, folds: int
) -> pd.DataFrame:
    by_group = allocation.set_index("group_id")["bucket"].to_dict()
    result = frozen.drop(columns=["split"]).copy()
    bucket = result["group_id"].astype(str).map(by_group)
    if bucket.isna().any():
        raise ValueError("Not every family has a cross-validation bucket")
    result["split"] = "train"
    result.loc[bucket.eq((fold + 1) % folds), "split"] = "validation"
    result.loc[bucket.eq(fold), "split"] = "test"
    if result.groupby("group_id")["split"].nunique().max() != 1:
        raise ValueError("A family crosses split boundaries")
    if set(result["split"]) != {"train", "validation", "test"}:
        raise ValueError("Every fold must have train, validation, and test data")
    return result.sort_values(["split", "group_id", "bgc_id"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--folds", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--reference-size", type=int, default=4)
    parser.add_argument("--cutoff", type=int, default=50)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    frozen = pd.read_csv(args.split)
    required = {"bgc_id", "mibig_reference_id", "group_id", "label_tier", "split"}
    missing = required.difference(frozen.columns)
    if missing:
        raise ValueError(f"Frozen manifest is missing columns: {sorted(missing)}")
    if frozen["bgc_id"].duplicated().any():
        raise ValueError("Frozen manifest contains duplicate BGC identifiers")
    if frozen.groupby("group_id")["split"].nunique().max() != 1:
        raise ValueError("Frozen manifest leaks families across splits")

    census = family_census(
        frozen, pfam_sets(args.atlas), args.reference_size, args.cutoff
    )
    development = census[
        census["original_split"].isin(["train", "validation"])
        & census["eligible_for_retrieval"]
    ]
    threshold = float(
        development["median_within_family_pfam_jaccard"].quantile(0.25, interpolation="linear")
    )
    census["domain_divergent_challenge"] = (
        census["eligible_for_retrieval"]
        & census["median_within_family_pfam_jaccard"].le(threshold)
    )
    allocation = balanced_buckets(census, args.folds, args.seed)
    census = census.merge(allocation[["group_id", "bucket"]], on="group_id", validate="one_to_one")
    census.to_csv(args.output / "family_census.csv", index=False)
    allocation.to_csv(args.output / "fold_allocation.csv", index=False)
    census.loc[census["domain_divergent_challenge"]].to_csv(
        args.output / "domain_divergent_challenge.csv", index=False
    )

    fold_summaries = []
    for fold in range(args.folds):
        manifest = build_fold_manifest(frozen, allocation, fold, args.folds)
        path = args.output / f"fold-{fold:02d}.csv"
        manifest.to_csv(path, index=False)
        counts = {
            split: {"bgcs": int(group["bgc_id"].nunique()), "groups": int(group["group_id"].nunique())}
            for split, group in manifest.groupby("split")
        }
        test_groups = set(manifest.loc[manifest["split"].eq("test"), "group_id"].astype(str))
        test_census = census[census["group_id"].isin(test_groups)]
        fold_summaries.append(
            {
                "fold": fold,
                "manifest": str(path.resolve()),
                "manifest_sha256": sha256(path),
                "counts": counts,
                "eligible_test_families": int(test_census["eligible_for_retrieval"].sum()),
                "challenge_test_families": int(test_census["domain_divergent_challenge"].sum()),
            }
        )

    metadata = {
        "schema_version": 1,
        "created_for": "TMLR reviewer request: larger grouped test and predefined challenging subset",
        "frozen_input_manifest": str(args.split.resolve()),
        "frozen_input_sha256": sha256(args.split),
        "atlas": str(args.atlas.resolve()),
        "atlas_sha256": sha256(args.atlas),
        "folds": args.folds,
        "allocation_seed": args.seed,
        "rotation": "test=bucket k; validation=bucket (k+1) mod K; train=all remaining buckets",
        "reference_size": args.reference_size,
        "recall_cutoff": args.cutoff,
        "eligible_definition": "family size > reference_size",
        "challenge_rule": {
            "feature": "median all-pairs within-family unweighted Pfam Jaccard",
            "threshold": threshold,
            "operator": "<=",
            "calibration_population": "eligible families in the frozen original train+validation splits",
            "quantile": 0.25,
            "uses_model_outcomes": False,
            "interpretation": "development-calibrated domain-divergent subset; not an independent biological benchmark",
        },
        "families": int(census["group_id"].nunique()),
        "eligible_families": int(census["eligible_for_retrieval"].sum()),
        "challenge_families": int(census["domain_divergent_challenge"].sum()),
        "fold_summaries": fold_summaries,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
