# TMLR revision protocol (Submission 11677)

Written 2026-09-11, before any revision experiment was run. Every result
produced under this protocol is reported, including results that weaken the
paper. Deviations are logged at the bottom with a date and a reason.

## Frozen inputs (verified against checkpoint provenance)

| Input | SHA-256 prefix |
|---|---|
| `hf_release/source/data/manifests/silver_split.csv` | `dc26fae17e54fd2a` |
| `community_atlas.csv` | `4a30a45f95576602` |
| `esm2_embeddings.h5` (truncated at 1,022 residues) | `2fd3c7b220c0cb26` |

The split, the 16 eligible test families, the 4-reference / 100-draw query
protocol and the per-seed evaluation seeds (20260810-20260814) are unchanged.

## Metric corrections

* The released `mrr` is the mean of 1/rank over **all** relevant items. It is
  reported as `mean_rr_all_positives` and replaced by `mrr_first`, the
  standard expected reciprocal rank of the first relevant item (exact under
  random ordering of tied scores).
* `recall_norm@50` = expected hits in the top 50 / min(50, n_relevant). Three
  test families have more than 50 positives, which caps plain Recall@50 below 1.
* Recall@50 stays the primary metric so the revision remains comparable with
  the submitted version.
* Before any new number is trusted, the revision evaluator must reproduce the
  released query-level metrics exactly (tolerance 1e-9).

## Experiments

| ID | Question | Model selection | Where |
|---|---|---|---|
| E1 | Corrected metrics for all released methods | none (released checkpoints) | laptop |
| E2 | Matched reference aggregation: embedding methods scored with max over references, Pfam with mean | none | laptop |
| E3 | Direct fusion: raw-ESM cosine + Pfam Jaccard | fusion weight beta on validation, released alpha-selection rule | laptop |
| E4 | Weighted Pfam retrained with a learning-rate grid {3e-4, 3e-3, 3e-2, 1e-1}; all other settings as released | learning rate = highest mean best-validation Recall@50 across the 5 seeds (ties: smaller rate); checkpoint = released early-stopping rule | laptop |
| E5 | Diagnostics: learned weights, per-family disagreements, sensitivity excluding tie-broken silver labels | none | laptop |
| E6 | Sequence-only BGC-SetNet (no Pfam input), Phase 1 + Phase 2, released hyperparameters, 5 seeds | released validation early stopping | DGX |
| E7 | Full-length ESM-2 embeddings (sliding windows for proteins longer than 1,022 residues) for raw ESM and sequence-only SetNet | as E6 | DGX |

The test split is scored exactly once per new method and seed, after its
selection is fixed on validation.

## Pre-specified analyses for E6, E7, and label sensitivity

Written before any E6, E7, or sensitivity result was available.

* **E6.** Sequence-only SetNet (mean and max reference aggregation) is
  compared with Pfam Jaccard (max) using the statistics below. It is also
  compared with Pfam-augmented SetNet under the same aggregation, as a
  paired difference with a bootstrap interval, to estimate what the Pfam
  input adds to the learned model.
* **E7.** Full-length embeddings are compared (a) with Pfam Jaccard (max),
  and (b) as the paired difference full-length minus truncated, for raw ESM
  (mean and max aggregation) and sequence-only SetNet (mean and max).
  Truncated and full-length runs share the same query draws.
* **E7b** (added 2026-09-11, before any E7 result). Pfam-augmented SetNet is
  retrained on full-length embeddings with the released settings, and
  evaluated together with its validation-selected ensemble. It is compared
  (a) with Pfam Jaccard (max) and (b) as full-length minus truncated, for
  both aggregations and for the ensemble.
* **Label sensitivity.** Every method in E1-E4 is re-evaluated on test with
  the 142 label-sensitive test BGCs removed from both the references and the
  candidates. Checkpoints and validation-selected weights are unchanged. We
  report how many families stay eligible (more than four members), the main
  and paired tables, and whether any conclusion about Pfam Jaccard changes
  sign or detectability.

## Statistics

* Unit of inference: the family (16), after averaging draws within each seed
  and then the 5 seeds.
* For each comparison with Pfam Jaccard (max): mean paired difference, 95%
  paired bootstrap interval over families (20,000 resamples), wins/ties/losses,
  the exact two-sided signed-rank p-value with zeros dropped, and the smallest
  p-value attainable given the number of non-zero differences.
* Holm correction applies to the Recall@50 comparisons of every learned or
  fused method with Pfam Jaccard (max), and the scope is stated in the paper.
* A bootstrap interval that contains 0 is reported as "no detectable
  difference". Equivalence is not claimed because no margin was specified in
  advance.

## Deviations

* 2026-09-11, regression tolerance for raw ESM. The smoke check reproduced
  Pfam (max and mean), Pfam-augmented SetNet and weighted Pfam to 2e-16. For
  raw ESM, Recall@50 matched in every query, but MAP differed in 6 of 32
  queries (at most 0.016, mean -0.001). Raw-ESM candidates contain about 17%
  exactly tied cosine scores (duplicate BGCs from near-identical genomes), and
  torch 2.14 (laptop) orders last-bit differences differently from torch 2.11
  (DGX), so tied blocks are resolved differently. The tolerance for raw-ESM
  tie-sensitive metrics is therefore relaxed and the difference is reported,
  not hidden. Recall@50 must still match exactly.
* 2026-09-11, full-run regression (seeds 20260810 and 20260813, 1,600
  queries each). Pfam (max and mean) and weighted Pfam match to 2e-16.
  Pfam-augmented SetNet and the ensemble match Recall@50 in every query. MRR
  (all positives), MAP and nDCG@50 differ in 2-8% of queries, by at most 0.023
  (0.038 for nDCG) per query and 3.3e-4 on the family-averaged values that are
  reported. The released run had more exact score ties (tie fraction 0.147 vs
  0.107), which fits embeddings encoded on the DGX GPU versus CPU here. Raw
  ESM: family-averaged Recall@50 differs by at most 1.4e-5 (one query), the
  other metrics by at most 6.5e-5. The same tolerance is accepted for these
  methods. New metrics for cosine-based methods are computed from the CPU
  encodings, so all revision numbers come from one consistent run.
* 2026-09-11, label-sensitivity run corrected before producing results. The
  first launch excluded all 1,474 label-sensitive BGCs from every split,
  which would also have changed the validation set used to select the ensemble
  and fusion weights. It was stopped during data loading and relaunched
  excluding only the 142 label-sensitive **test** BGCs, as specified.
  Validation selection is unchanged.
