# Anonymous supplementary artifact

This archive supports the anonymized TMLR submission. It contains the exact frozen silver-label split, five checkpoints for each final model family, per-seed and aggregate evaluation outputs, model source code, configurations, Pfam vocabularies, and an anonymized checkpoint manifest.

## Scope

The split manifest `data/manifests/silver_split.csv` has SHA-256 `dc26fae17e54fd2ad41a9e10353b3da3e0aacf3144b64f6ee62e8341b4360555`, matching the manuscript.

Raw genome assemblies, generated atlas tables, frozen ESM-2 embeddings, and raw protein annotations are excluded because of size and upstream-data distribution constraints. The supplied checkpoints and result tables support audit of the reported five-seed family-level results. Recreating retrieval scores from raw inputs requires those excluded inputs.

## Verification and checkpoint loading

Use Python 3.10--3.12. From the extracted archive root:

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# Verify the frozen split and all ten checkpoint SHA-256 values.
.venv/bin/python verify_supplement.py

# Additionally instantiate each architecture and strict-load every checkpoint.
.venv/bin/python verify_supplement.py --load-models
```

The verification utility compares the checkpoint hashes, split hash, and parameter counts against `provenance/checkpoint_manifest.json`. The model source snapshot is available under `source/src/bgc_retrieval`.

For `pfam_setnet`, inference requires frozen ESM-2 gene embeddings, relative gene positions, a padding mask, and BGC-level Pfam tokens encoded with the seed-specific `pfam_vocab.json`. The `weighted_pfam_jaccard` model requires Pfam tokens only and exposes learned domain weights and pairwise weighted-Jaccard scoring.

All content in this archive is anonymized for double-blind review.
