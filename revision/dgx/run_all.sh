#!/usr/bin/env bash
# E6 + E7 on the DGX, end to end. Run from ~/deeplearning_bgc_revision:
#   nohup bash revision/dgx/run_all.sh > revision/logs/run_all.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
P=.venv/bin/python
H5=local_assets_move_me/misc/esm2_embeddings.h5
FULL=local_assets_move_me/misc/esm2_embeddings_fulllength.h5
FASTA=local_assets_move_me/data/root_data/filtered_proteins.fasta
CONFIG=revision/configs/revision_dgx.yaml
mkdir -p revision/logs
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "E6 training (sequence-only SetNet, released embeddings) started in background"
$P revision/dgx/train_seq_setnet.py --h5 "$H5" --tag rev-setnet_seq > revision/logs/e6_train.log 2>&1 &
E6=$!

stamp "E7 full-length embedding started"
$P revision/dgx/esm_full_length.py --fasta "$FASTA" --h5-in "$H5" --h5-out "$FULL" > revision/logs/e7_embed.log 2>&1
stamp "E7 full-length embedding finished"

stamp "E7 training (sequence-only SetNet, full-length embeddings) started"
$P revision/dgx/train_seq_setnet.py --h5 "$FULL" --tag rev-setnet_seq_full > revision/logs/e7_train.log 2>&1
stamp "E7 training finished; waiting for E6"
wait "$E6"
stamp "E6 training finished"

stamp "E6 evaluation"
$P revision/evaluate_v2.py --config "$CONFIG" --methods setnet_seq,setnet_seq_refmax \
  --seq-template "revision/runs/rev-setnet_seq-seed-{seed}-main/phase2_best.pt" \
  --out revision/runs/eval_e6 --threads 16 > revision/logs/e6_eval.log 2>&1

stamp "E7 evaluation"
$P revision/evaluate_v2.py --config "$CONFIG" --h5 "$FULL" --suffix _full \
  --methods raw_esm_mean,raw_esm_mean_refmax,setnet_seq,setnet_seq_refmax \
  --seq-template "revision/runs/rev-setnet_seq_full-seed-{seed}-main/phase2_best.pt" \
  --out revision/runs/eval_e7 --threads 16 > revision/logs/e7_eval.log 2>&1
stamp "all done"
