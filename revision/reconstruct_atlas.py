#!/usr/bin/env python3
"""Rebuild the atlas, silver labels, and split membership from the shipped upstream tables.

Inputs (supplement data/):
  all_bgcs_combined.csv.gz          every DeepBGC detection (before filtering)
  master_gene_annotations.csv.gz    genes merged with BLASTp hits (coverage >= 50%)
  atlas_bgcs.csv.gz                 the released atlas, used to check the result and
                                    to supply the recorded choice for tied labels

Rules, as in the released pipeline:
  atlas   = DeepBGC score >= 0.7 and mean BLASTp identity over hits >= 40%,
            keeping only the GCF copy of an assembly present as GCA and GCF;
  label   = MIBiG accession with the most hit rows, if at least 3;
  groups  = labels with at least 3 member BGCs enter the split.

When several accessions tie for the most hit rows, the released pipeline chose
one with an unstable sort, so the choice depends on the pandas version. This
script therefore takes tied choices from the released atlas, after checking
that each recorded choice is one of the tied accessions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def dedup_keep(genomes: set[str]) -> set[str]:
    by_base: dict[str, list[str]] = {}
    for genome in genomes:
        by_base.setdefault(genome.replace("GCA_", "").replace("GCF_", ""), []).append(genome)
    keep = set()
    for members in by_base.values():
        gcf = [g for g in members if g.startswith("GCF_")]
        keep.add(gcf[0] if gcf else members[0])
    return keep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data", help="directory with the shipped tables")
    parser.add_argument("--split", default=None, help="silver_split.csv (for the membership check)")
    args = parser.parse_args()
    data = Path(args.data)
    bgcs = pd.read_csv(data / "all_bgcs_combined.csv.gz")
    if "bgc_id" not in bgcs.columns and "bgc_candidate_id" in bgcs.columns:
        bgcs = bgcs.rename(columns={"bgc_candidate_id": "bgc_id"})
    genes = pd.read_csv(data / "master_gene_annotations.csv.gz",
                        usecols=["genome_id", "bgc_id", "gene_id", "mibig_id", "pident"])
    released = pd.read_csv(data / "atlas_bgcs.csv.gz", usecols=["bgc_id", "silver_mibig_reference"])

    identity = (genes[genes["pident"] > 0].groupby(["genome_id", "bgc_id"])["pident"].mean()
                .rename("avg_mibig_identity").reset_index())
    table = bgcs.merge(identity, on=["genome_id", "bgc_id"], how="left").fillna({"avg_mibig_identity": 0})
    atlas = table[(table["deepbgc_score"] >= 0.7) & (table["avg_mibig_identity"] >= 40.0)]
    atlas = atlas[atlas["genome_id"].isin(dedup_keep(set(atlas["genome_id"])))]
    print(f"atlas BGCs: {len(atlas)} (released 6,953) | assemblies: {atlas['genome_id'].nunique()} (182)"
          f" | identical membership: {set(atlas['bgc_id']) == set(released['bgc_id'])}")

    hits = genes[(genes["mibig_id"] != "No Match") & genes["bgc_id"].isin(set(atlas["bgc_id"]))].copy()
    hits["reference"] = hits["mibig_id"].str.extract(r"(BGC\d+)")[0]
    counts = hits.groupby(["bgc_id", "reference"]).size().reset_index(name="rows")
    strong = counts[counts["rows"] >= 3]
    best = strong[strong["rows"] == strong.groupby("bgc_id")["rows"].transform("max")]
    options = best.groupby("bgc_id")["reference"].apply(set)
    recorded = released.dropna().set_index("bgc_id")["silver_mibig_reference"]

    tied = options[options.apply(len) > 1]
    untied = options[options.apply(len) == 1].apply(lambda refs: next(iter(refs)))
    common = untied.index.intersection(recorded.index)
    untied_agree = bool((untied.loc[common] == recorded.loc[common]).all())
    same_labeled = set(options.index) == set(recorded.index)
    recorded_valid = all(recorded.get(bgc) in refs for bgc, refs in tied.items())
    print(f"labeled BGCs: {len(options)} (5,476), same set as released: {same_labeled}"
          f" | untied labels identical: {untied_agree}"
          f" | tied BGCs: {len(tied)} (347), recorded choice is a tied accession: {recorded_valid}")

    labels = pd.concat([untied, recorded.reindex(tied.index)])
    sizes = labels.value_counts()
    in_split = labels[labels.isin(sizes[sizes >= 3].index)]
    print(f"BGCs in groups of >= 3: {len(in_split)} (5,325) | groups: {in_split.nunique()} (140)")
    if args.split:
        split = pd.read_csv(args.split)
        same_members = set(split["bgc_id"]) == set(in_split.index)
        same_groups = (split.set_index("bgc_id")["group_id"].astype(str) == in_split.reindex(split["bgc_id"]).values).all()
        print(f"split membership identical: {same_members} | group assignment identical: {bool(same_groups)}")


if __name__ == "__main__":
    main()
