# DGX runbook for the TMLR revision (E6, E7)

Everything runs over `ssh dgx`. New work goes under `~/deeplearning_bgc_revision/`;
nothing in the existing `~/deeplearning_bgc/` tree is modified or deleted.

## 0. Read-only inventory

```bash
ssh dgx 'hostname; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv; nproc; free -g | sed -n 2p; df -h ~ | tail -1'
ssh dgx 'grep -rhoE "\"architecture\": *\"[a-z_]+\"" --include=config.json ~/deeplearning_bgc 2>/dev/null | sort | uniq -c'
ssh dgx 'find ~/deeplearning_bgc -maxdepth 3 -type d \( -iname "*residual*" -o -iname "*campaign*" -o -name "paper-*" \) | sort | head -80'
ssh dgx 'sha256sum ~/deeplearning_bgc/community_atlas.csv ~/deeplearning_bgc/esm2_embeddings.h5'
ssh dgx 'ls ~/deeplearning_bgc/*.fasta ~/deeplearning_bgc/data/*.fasta 2>/dev/null; ls -d ~/deeplearning_bgc/.venv* ~/deeplearning_bgc/*/.venv 2>/dev/null'
```

Expected hashes: atlas `4a30a45f95576602…`, embeddings `2fd3c7b220c0cb26…`.
If a sequence-only (`"setnet"`) run already exists, evaluate it first and skip E6.

## 1. Sync code (small)

```bash
rsync -a --relative revision/metrics_v2.py revision/evaluate_v2.py revision/dgx/ revision/configs/ \
  hf_release/source/src hf_release/source/data/manifests \
  hf_release/artifacts/paper-v5-pfam_setnet-seed-2026081?-main/config.json \
  dgx:~/deeplearning_bgc_revision/
```

Large inputs are linked, not copied: `ln -s ~/deeplearning_bgc/community_atlas.csv` and
`ln -s ~/deeplearning_bgc/esm2_embeddings.h5` inside `~/deeplearning_bgc_revision/`.

## 2. Smoke test (1 seed, 1 epoch each phase)

```bash
python revision/dgx/train_seq_setnet.py --h5 esm2_embeddings.h5 --seeds 20260810 \
  --phase1-epochs 1 --phase2-epochs 1 --tag smoke --run-root revision/runs
```

## 3. E6: sequence-only SetNet, 5 seeds

```bash
nohup python revision/dgx/train_seq_setnet.py --h5 esm2_embeddings.h5 > revision/logs/e6.log 2>&1 &
```

## 4. E7: full-length embeddings, then sequence-only SetNet on them

```bash
nohup python revision/dgx/esm_full_length.py --fasta <filtered_proteins.fasta> \
  --h5-in esm2_embeddings.h5 --h5-out esm2_embeddings_fulllength.h5 > revision/logs/e7_embed.log 2>&1 &
nohup python revision/dgx/train_seq_setnet.py --h5 esm2_embeddings_fulllength.h5 \
  --tag rev-setnet_seq_full > revision/logs/e7_train.log 2>&1 &
```

The embedding script aborts if re-embedding short proteins does not reproduce
the released vectors (1 - cosine > 1e-3).

## 5. Evaluate on the DGX and pull back only results

Evaluation on the DGX uses the same torch version as the released runs, so
raw-ESM ties resolve identically. It needs a DGX copy of
`revision/configs/revision.yaml` with the DGX paths.

```bash
python revision/evaluate_v2.py --config revision/configs/revision_dgx.yaml \
  --methods raw_esm_mean,setnet_seq,setnet_seq_refmax \
  --seq-template "revision/runs/rev-setnet_seq-seed-{seed}-main/phase2_best.pt" --out revision/runs/eval_e6
python revision/evaluate_v2.py --config revision/configs/revision_dgx.yaml --h5 esm2_embeddings_fulllength.h5 \
  --methods raw_esm_mean,raw_esm_mean_refmax,setnet_seq,setnet_seq_refmax \
  --seq-template "revision/runs/rev-setnet_seq_full-seed-{seed}-main/phase2_best.pt" --out revision/runs/eval_e7
```

Pull back `revision/runs/eval_e6`, `revision/runs/eval_e7`, the run directories
without optimizer-heavy extras, and `revision/logs/`.
