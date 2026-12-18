#!/usr/bin/env bash
# E7b: Pfam-augmented SetNet retrained on full-length embeddings. Waits until
# the E7 embedding in run_all.sh has finished (its summary JSON is written
# last), then trains alongside E7 and evaluates. Run from ~/deeplearning_bgc_revision:
#   nohup bash revision/dgx/run_optional.sh > revision/logs/run_optional.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
P=.venv/bin/python
FULL=local_assets_move_me/misc/esm2_embeddings_fulllength.h5
CONFIG=revision/configs/revision_dgx.yaml
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "waiting for full-length embeddings"
until [ -f "${FULL%.h5}.json" ]; do sleep 60; done
stamp "E7b training (Pfam-augmented SetNet, full-length embeddings) started"
$P revision/dgx/train_seq_setnet.py --h5 "$FULL" --architecture pfam_setnet --tag rev-setnet_pfam_full \
  > revision/logs/e7b_train.log 2>&1
stamp "E7b training finished; evaluation started"
$P revision/evaluate_v2.py --config "$CONFIG" --h5 "$FULL" --suffix _full \
  --methods setnet_pfam,setnet_pfam_refmax,ensemble \
  --pfam-template "revision/runs/rev-setnet_pfam_full-seed-{seed}-main/phase2_best.pt" \
  --out revision/runs/eval_e7b --threads 8 > revision/logs/e7b_eval.log 2>&1
stamp "all done"
