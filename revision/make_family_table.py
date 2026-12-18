#!/usr/bin/env python3
"""Per-family diagnostics table (Appendix D) and the diagnostic statistics quoted in Section 4.3/4.7."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def signed(value: float) -> str:
    return f"{value:+.3f}".replace("-", "$-$") if abs(value) >= 5e-4 else "0"


def main() -> None:
    table = pd.read_csv(ROOT / "revision/results/family_disagreements.csv", index_col=0)
    table = table.dropna(subset=["n_pos"]).sort_values("dR50_rawESMmax")
    lines = [
        r"\begin{table}[h]",
        r"\caption{Per-family diagnostics for the 16 eligible test families: positives per query, Pfam Jaccard "
        r"(max) Recall@50 and first-hit MRR, mean pairwise Pfam Jaccard among family members (within-family "
        r"overlap), number of label-sensitive BGCs, and differences from Pfam Jaccard for raw ESM and "
        r"Pfam-augmented SetNet (both with maximum aggregation) and for the ensemble.}",
        r"\label{tab:family}", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrcccrccc@{}}", r"\toprule",
        r" & & \multicolumn{2}{c}{Pfam Jaccard} & Within-family & Label- & \multicolumn{2}{c}{$\Delta$R@50} & $\Delta$MRR \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){7-8}",
        r"Family & $|P|$ & R@50 & MRR & overlap & sensitive & raw ESM & SetNet+Pfam & ensemble \\", r"\midrule",
    ]
    for family, row in table.iterrows():
        lines.append(" & ".join([
            rf"\texttt{{{family}}}", f"{int(row.n_pos)}", f"{row.R50_pfam:.3f}", f"{row.MRR_pfam:.3f}",
            f"{row.within_family_pfam_J:.2f}", f"{int(row.label_sensitive)}",
            signed(row.dR50_rawESMmax), signed(row.dR50_setnetmax), signed(row.dMRR_ens),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    output = ROOT / "tmlr_revision/tables/family_disagreements.tex"
    output.write_text("\n".join(lines) + "\n")

    weights = []
    for path in sorted(glob.glob(str(ROOT / "revision/runs/wpfam-lr0.1-seed-*/phase2_best.pt"))):
        raw = torch.load(path, map_location="cpu", weights_only=False)["model_state"]["raw_weights"].float()
        weights.append(F.softplus(raw)[2:].numpy())
    pairs = [spearmanr(weights[i], weights[j]).statistic for i in range(len(weights)) for j in range(i + 1, len(weights))]
    diagnostics = {
        "weighted_pfam_lr0.1_cross_seed_spearman_mean": float(sum(pairs) / len(pairs)),
        "weighted_pfam_lr0.1_cross_seed_spearman_min": float(min(pairs)),
        "spearman_within_family_overlap_vs_raw_esm_max_gain": float(
            spearmanr(table["within_family_pfam_J"], table["dR50_rawESMmax"]).statistic),
        "mean_pfam_tie_fraction_over_families": float(table["pfam_tie"].mean()),
        "pfam_tie_fraction_range": [float(table["pfam_tie"].min()), float(table["pfam_tie"].max())],
    }
    (ROOT / "revision/results/diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    print(json.dumps(diagnostics, indent=2))
    print("wrote", output)


if __name__ == "__main__":
    main()
