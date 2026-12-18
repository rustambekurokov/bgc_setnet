# Grouped cross-validation and ceiling analysis protocol

This is an additive revision experiment for the TMLR request concerning the
16-family effective test set and Pfam Recall@50 ceiling. It does **not** alter
or replace `hf_release/source/data/manifests/silver_split.csv` or any submitted
result.

## Locked design

- Input labels are the same 5,325 silver-labelled BGCs and 140 family groups
  in the frozen submitted manifest.
- Seven family buckets are constructed before new model outputs are inspected.
  The 112 retrieval-eligible families (more than four members) and 28 smaller
  families divide exactly into 16 eligible and four smaller families per
  bucket.
- For fold `k`, bucket `k` is test, bucket `(k+1) mod 7` is validation, and
  the remaining five buckets are training. Every family is tested once and no
  family crosses a split boundary.
- The original five seeds, four references, 100 deterministic query draws,
  Recall@50 primary metric, maximum-reference aggregation, and family-level
  unit of inference remain fixed.
- Each learned model is initialized, Phase-1 trained, Phase-2 trained, and
  selected separately for every fold and seed. Phase 2 is selected only by
  that fold's validation Recall@50. Fusion weights are selected only on the
  fold's validation partition.
- Test outputs are written only after the fold-specific checkpoint and
  validation selections exist.

## Predefined domain-divergent subset

The challenge feature is median all-pairs within-family unweighted Pfam
Jaccard. The numerical threshold is locked by
`revision/grouped_cv_build.py` as the lower quartile among retrieval-eligible
families in the **original frozen train+validation splits**. A family enters
the subset when its median is at or below that threshold. No learned-model or
retrieval outcome is used to define it.

This subset addresses domain divergence within the existing silver labels. It
is not an independent product/pathway benchmark and must not be described as
one.

## Commands

Build and lock manifests (CPU, seconds):

```bash
python revision/grouped_cv_build.py
```

Train one fold/seed/architecture (GPU):

```bash
python revision/grouped_cv_runner.py train --fold 0 --seed 20260810 \
  --architecture setnet --require-cuda
python revision/grouped_cv_runner.py train --fold 0 --seed 20260810 \
  --architecture pfam_setnet --require-cuda
```

Evaluate after both checkpoints exist (CPU is valid; GPU speeds encoding):

```bash
python revision/grouped_cv_runner.py evaluate --fold 0 --seed 20260810 \
  --require-all-checkpoints
```

Repeat for folds `0..6` and seeds `20260810..20260814`, then aggregate:

```bash
python revision/grouped_cv_analyze.py
```

Every command refuses to overwrite a completed output directory. Smoke-test
epoch/draw overrides exist but outputs from overrides are not publication
eligible.

## Work estimate before launch

Prior runs on the available DGX took about 21--24 minutes per sequence-only
seed and 14--17 minutes per Pfam-augmented seed. The complete campaign has 70
neural runs (7 folds x 5 seeds x 2 architectures), approximately 22--27 GPU
hours on one comparable GPU before evaluation and scheduling overhead. With
two GPUs and one architecture per GPU, elapsed time is approximately 11--14
hours. No long GPU job is launched by the manifest builder or analyzer.
