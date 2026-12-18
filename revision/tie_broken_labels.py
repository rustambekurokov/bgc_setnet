#!/usr/bin/env python3
"""E5: BGCs whose silver label was chosen between tied MIBiG references.

Reapplies the released labeling rule (>= 3 genes hitting the same MIBiG
reference; most supporting genes wins) and lists every BGC where two or more
references tie for the most supporting genes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    atlas = pd.read_csv(ROOT / "community_atlas.csv", usecols=["bgc_id", "compound_family"])
    genes = pd.read_csv(ROOT / "bioinformatics/master_gene_annotations.csv", usecols=["bgc_id", "mibig_id"])
    split = pd.read_csv(ROOT / "hf_release/source/data/manifests/silver_split.csv")
    hits = genes[(genes["mibig_id"] != "No Match") & genes["bgc_id"].isin(set(atlas["bgc_id"]))].copy()
    hits["reference"] = hits["mibig_id"].str.extract(r"(BGC\d+)")[0]
    counts = hits.groupby(["bgc_id", "reference"]).size().reset_index(name="genes")
    strong = counts[counts["genes"] >= 3]
    best = strong[strong["genes"] == strong.groupby("bgc_id")["genes"].transform("max")]
    tied = best.groupby("bgc_id").agg(
        tied_references=("reference", lambda values: ";".join(sorted(values))),
        n_tied=("reference", "size"), supporting_genes=("genes", "first"),
    ).reset_index()
    tied = tied[tied["n_tied"] > 1].merge(atlas, on="bgc_id", how="left")
    tied = tied.merge(split[["bgc_id", "split", "group_id"]], on="bgc_id", how="left")
    tied["split"] = tied["split"].fillna("not_in_split")
    output = ROOT / "revision/results/tie_broken_bgcs.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    tied.to_csv(output, index=False)
    print(f"tie-broken labels: {len(tied)} of {best['bgc_id'].nunique()} labeled BGCs")
    print(tied["split"].value_counts().to_string())
    test = tied[tied["split"] == "test"]
    print("test families affected:", test["group_id"].value_counts().to_dict())
    print("assigned label matches one of the tied references:",
          bool((tied.apply(lambda row: row["compound_family"] in row["tied_references"].split(";"), axis=1)).all()))


if __name__ == "__main__":
    main()
