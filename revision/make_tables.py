#!/usr/bin/env python3
"""Write the revision's LaTeX tables directly from analysis_v2 outputs (no hand-copied numbers).

Each method occupies two rows: point values on the first, 95% intervals in
small type on the second.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [
    ("Domain content", ["pfam_jaccard_max", "pfam_jaccard_mean", "weighted_pfam_v6", "weighted_pfam_retrained"]),
    ("Sequence-derived", ["raw_esm_mean", "raw_esm_mean_refmax", "setnet_seq", "setnet_seq_refmax",
                          "setnet_pfam", "setnet_pfam_refmax"]),
    ("Combined", ["ensemble", "fusion_raw_esm_pfam"]),
    ("Full-length ESM-2 embeddings", ["raw_esm_mean_full", "raw_esm_mean_refmax_full",
                                      "setnet_seq_full", "setnet_seq_refmax_full",
                                      "setnet_pfam_full", "setnet_pfam_refmax_full", "ensemble_full"]),
]
NAMES = {
    "pfam_jaccard_max": "Pfam Jaccard (max)",
    "pfam_jaccard_mean": "Pfam Jaccard (mean)",
    "weighted_pfam_v6": "Weighted Pfam, submitted",
    "weighted_pfam_retrained": "Weighted Pfam, retrained",
    "raw_esm_mean": "Raw ESM (mean)",
    "raw_esm_mean_refmax": "Raw ESM (max)",
    "setnet_seq": "SetNet, no Pfam (mean)",
    "setnet_seq_refmax": "SetNet, no Pfam (max)",
    "setnet_pfam": "SetNet + Pfam (mean)",
    "setnet_pfam_refmax": "SetNet + Pfam (max)",
    "ensemble": "Ensemble: SetNet + Pfam",
    "fusion_raw_esm_pfam": "Fusion: raw ESM + Pfam",
    "raw_esm_mean_full": "Raw ESM (mean)",
    "raw_esm_mean_refmax_full": "Raw ESM (max)",
    "setnet_seq_full": "SetNet, no Pfam (mean)",
    "setnet_seq_refmax_full": "SetNet, no Pfam (max)",
    "setnet_pfam_full": "SetNet + Pfam (mean)",
    "setnet_pfam_refmax_full": "SetNet + Pfam (max)",
    "ensemble_full": "Ensemble: SetNet + Pfam",
}
MAIN_METRICS = [("recall@50", "R@50"), ("recall_norm@50", r"R$_{\mathrm{norm}}$@50"),
                ("mrr_first", "MRR"), ("map", "MAP"), ("ndcg@50", "nDCG@50")]
PAIRED_METRICS = [("recall@50", "R@50"), ("mrr_first", "MRR")]
SECONDARY_METRICS = [("map", "MAP"), ("recall_norm@50", r"R$_{\mathrm{norm}}$@50")]


def small(text: str) -> str:
    return rf"{{\scriptsize {text}}}"


def signed(value: float, digits: int = 4) -> str:
    return f"{value:+.{digits}f}".replace("-", "$-$")


def interval(low: float, high: float, formatter) -> str:
    return small(rf"[{formatter(low)},\,{formatter(high)}]")


def main_table(summary: pd.DataFrame, caption: str, label: str) -> str:
    present = set(summary["method"])
    width = len(MAIN_METRICS) + 1
    lines = [r"\begin{table}[t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering",
             r"\setlength{\tabcolsep}{4pt}", r"\small",
             r"\begin{tabular}{@{}l" + "c" * len(MAIN_METRICS) + "@{}}", r"\toprule",
             "Method & " + " & ".join(name for _, name in MAIN_METRICS) + r" \\"]
    for title, methods in GROUPS:
        methods = [m for m in methods if m in present]
        if not methods:
            continue
        lines += [r"\midrule", rf"\multicolumn{{{width}}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for method in methods:
            rows = summary[summary["method"] == method].set_index("metric")
            values = [f"{rows.loc[m, 'mean']:.3f}" for m, _ in MAIN_METRICS]
            bounds = [interval(rows.loc[m, "ci_low"], rows.loc[m, "ci_high"], lambda v: f"{v:.3f}")
                      for m, _ in MAIN_METRICS]
            lines.append(NAMES[method] + " & " + " & ".join(values) + r" \\")
            lines.append(" & " + " & ".join(bounds) + r" \\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def paired_table(paired: pd.DataFrame, metrics: list[tuple[str, str]], caption: str, label: str,
                 holm: bool) -> str:
    present = set(paired["method"])
    columns = "ccc" * len(metrics) + ("c" if holm else "")
    header = " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for _, name in metrics)
    header += r" & Holm \\" if holm else r" \\"
    units = "Method" + r" & $\Delta$ & W/T/L & $p$ ($p_{\min}$)" * len(metrics)
    units += r" & $p$ \\" if holm else r" \\"
    lines = [r"\begin{table}[t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering",
             r"\setlength{\tabcolsep}{3pt}", r"\small", r"\begin{tabular}{@{}l" + columns + "@{}}", r"\toprule",
             header, " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(metrics))),
             units, r"\midrule"]
    for _, methods in GROUPS:
        for method in [m for m in methods if m in present and m != "pfam_jaccard_max"]:
            rows = paired[paired["method"] == method].set_index("metric")
            first, second = [NAMES[method]], [""]
            for metric, _ in metrics:
                row = rows.loc[metric]
                first += [signed(row.mean_delta), f"{row.wins}/{row.ties}/{row.losses}",
                          rf"{row.p_exact:.3f} ({row.min_attainable_p:.3f})"]
                second += [interval(row.ci_low, row.ci_high, signed), "", ""]
            if holm:
                value = rows.loc["recall@50", "p_holm"]
                first.append("--" if pd.isna(value) else f"{value:.3f}")
                second.append("")
            lines.append(" & ".join(first) + r" \\")
            lines.append(" & ".join(second) + r" \\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "revision/results"))
    parser.add_argument("--out", default=str(ROOT / "tmlr_revision/tables"))
    parser.add_argument("--prefix", default="main")
    parser.add_argument("--caption-note", default="")
    args = parser.parse_args()
    results, output = Path(args.results), Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(results / "summary.csv")
    paired = pd.read_csv(results / "paired_comparisons.csv")
    families = int(summary["families"].max())
    note = f" {args.caption_note}" if args.caption_note else ""
    paired_caption = (
        f"Paired family-level differences from Pfam Jaccard (max) over {families} families: mean difference with "
        f"95\\% paired bootstrap interval below it, wins/ties/losses, exact two-sided signed-rank $p$ with zero "
        f"differences removed, and in parentheses the smallest $p$ attainable with the non-zero differences."
    )
    (output / f"{args.prefix}_results.tex").write_text(main_table(
        summary,
        f"Retrieval on {families} eligible test families: mean over families (draws and five seeds averaged within "
        f"each family) with the 95\\% family bootstrap interval below it. MRR is the standard first-hit MRR.{note}",
        f"tab:{args.prefix}_results"))
    (output / f"{args.prefix}_paired.tex").write_text(paired_table(
        paired, PAIRED_METRICS,
        paired_caption + f" Holm: Recall@50 comparisons of learned and fused methods.{note}",
        f"tab:{args.prefix}_paired", holm=True))
    (output / f"{args.prefix}_paired_secondary.tex").write_text(paired_table(
        paired, SECONDARY_METRICS, paired_caption + note, f"tab:{args.prefix}_paired_secondary", holm=False))
    print("wrote", sorted(path.name for path in output.glob(f"{args.prefix}_*.tex")))


if __name__ == "__main__":
    main()
