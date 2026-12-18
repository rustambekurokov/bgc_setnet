#!/usr/bin/env bash
# After the DGX run finishes: pull E6/E7 outputs, run every pre-specified
# analysis (PROTOCOL.md), regenerate tables/figure/supplement, rebuild the PDF.
set -euo pipefail
cd "$(dirname "$0")/.."
DGX=r.urokov@spark-1.idrock.uz:deeplearning_bgc_revision
PY=revision/.venv/bin/python

echo "== pull DGX outputs"
rsync -a "$DGX"/revision/runs/eval_e6 "$DGX"/revision/runs/eval_e7 "$DGX"/revision/runs/eval_e7b revision/runs/
rsync -a --include='*/' --include='config.json' --include='phase2_best.pt' --include='*history.json' --exclude='*' \
  "$DGX"/revision/runs/ revision/runs/ --prune-empty-dirs
rsync -a "$DGX"/revision/logs/ revision/logs/dgx/
rsync -a "$DGX"/local_assets_move_me/misc/esm2_embeddings_fulllength.json revision/results/ 2>/dev/null || true

echo "== main analysis (E1-E4 + E6)"
$PY revision/analysis_v2.py --runs revision/runs/eval_v2 revision/runs/eval_e6 --out revision/results \
  > revision/results/analysis_main.txt

echo "== E6: sequence-only vs Pfam-augmented SetNet (same aggregation)"
$PY revision/analysis_v2.py --runs revision/runs/eval_v2 revision/runs/eval_e6 --baseline setnet_pfam \
  --methods setnet_seq --out revision/results_e6_mean > revision/results_e6_mean.txt
$PY revision/analysis_v2.py --runs revision/runs/eval_v2 revision/runs/eval_e6 --baseline setnet_pfam_refmax \
  --methods setnet_seq_refmax --out revision/results_e6_max > revision/results_e6_max.txt

echo "== E7: full-length vs Pfam, and full-length minus truncated"
$PY revision/analysis_v2.py --runs revision/runs/eval_e7 revision/runs/eval_e7b --out revision/results_e7 > revision/results_e7.txt
for pair in raw_esm_mean:raw_esm_mean_full raw_esm_mean_refmax:raw_esm_mean_refmax_full \
            setnet_seq:setnet_seq_full setnet_seq_refmax:setnet_seq_refmax_full \
            setnet_pfam:setnet_pfam_full setnet_pfam_refmax:setnet_pfam_refmax_full ensemble:ensemble_full; do
  base=${pair%%:*}; full=${pair##*:}
  $PY revision/analysis_v2.py --runs revision/runs/eval_v2 revision/runs/eval_e6 revision/runs/eval_e7 revision/runs/eval_e7b \
    --baseline "$base" --methods "$full" --out "revision/results_e7_vs_truncated/$base" \
    > "revision/results_e7_vs_truncated_$base.txt"
done

echo "== tables, figure, supplement, PDF"
$PY revision/make_tables.py
$PY revision/make_tables.py --results revision/results_e7 --prefix e7 --caption-note "Full-length ESM-2 embeddings (E7)."
(cd revision && ../$PY make_figures.py)
bash revision/make_supplement.sh
(cd tmlr_revision && pdflatex -interaction=nonstopmode main.tex >/dev/null && bibtex main >/dev/null \
  && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex > build.log; \
  echo "PDF errors: $(grep -c '^! ' build.log)")
echo "== done"
