#!/usr/bin/env python3
"""E4: retrain weighted Pfam Jaccard over a learning-rate grid.

The released weighted-Pfam runs (lr 3e-4) ended with every domain weight
within 2% of its initial value of 1.0, so the model never departed from plain
Jaccard. This script reruns the released trainer unchanged except for the
learning rate. The rate is chosen on validation only (see PROTOCOL.md, E4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf_release/source/src"))

from bgc_retrieval.config import load_config  # noqa: E402
from bgc_retrieval.data import BGCEmbeddingDataset, build_pfam_vocab  # noqa: E402
from bgc_retrieval.model import ModelConfig, build_model  # noqa: E402
from bgc_retrieval.splits import load_split  # noqa: E402
from bgc_retrieval.training import train_weighted_pfam  # noqa: E402

SEEDS = (20260810, 20260811, 20260812, 20260813, 20260814)


class PfamOnlyDataset(BGCEmbeddingDataset):
    """Same BGCs and Pfam tokens as the released dataset, without reading ESM.

    Weighted Pfam never uses gene embeddings, so each item carries a single
    zero vector to satisfy the shared collate function.
    """

    def __getitem__(self, index: int) -> dict[str, object]:
        bgc_id = self.bgc_ids[index]
        return {
            "gene_embeddings": torch.zeros(1, self.esm_dimension),
            "relative_positions": torch.zeros(1),
            "bgc_id": bgc_id,
            "gene_ids": [],
            "pfam_tokens": torch.tensor(self.pfam_tokens_by_bgc[bgc_id], dtype=torch.long),
            "group_id": self.group_by_bgc[bgc_id],
            "label_tier": self.tier_by_bgc[bgc_id],
            "split": self.split_by_bgc[bgc_id],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "revision/configs/revision.yaml"))
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--epochs", type=int, help="override (smoke tests only)")
    parser.add_argument("--run-root", default=str(ROOT / "revision/runs"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    config = load_config(args.config)
    atlas = config.resolve_path("data", "atlas_csv")
    h5 = config.resolve_path("data", "embeddings_h5")
    split_path = config.resolve_path("project", "manifest_root") / "silver_split.csv"
    assignments = load_split(split_path)
    vocab = build_pfam_vocab(atlas, assignments.loc[assignments["split"].eq("train"), "bgc_id"])
    train = assignments[assignments["split"] == "train"].copy()
    validation = assignments[assignments["split"] == "validation"].copy()
    train_dataset = PfamOnlyDataset(h5, atlas, train, 1280, vocab)
    validation_dataset = PfamOnlyDataset(h5, atlas, validation, 1280, vocab)

    released = json.loads(
        (ROOT / "hf_release/artifacts/paper-v6-weighted_pfam-seed-20260810-main/config.json").read_text()
    )
    model_values = dict(released["model"])
    model_values["pfam_vocab_size"] = len(vocab) + 2
    for seed in args.seeds:
        training = dict(released["training"])
        training.update({"learning_rate": args.learning_rate, "num_workers": 0})
        if args.epochs:
            training["phase2_epochs"] = args.epochs
        run_dir = Path(args.run_root) / f"wpfam-lr{args.learning_rate:g}-seed-{seed}"
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.json").write_text(
            json.dumps({**released, "model": model_values, "training": training}, indent=2, sort_keys=True)
        )
        model = build_model(ModelConfig.from_dict(model_values))
        checkpoint = train_weighted_pfam(
            model, ModelConfig.from_dict(model_values), train_dataset, validation_dataset, validation,
            split_path, [atlas], run_dir, training, seed,
        )
        history = json.loads((run_dir / "phase2_history.json").read_text())
        best = max(history, key=lambda row: row["validation_recall@50"])
        weights = model.domain_weights().detach()[2:]
        print(json.dumps({
            "lr": args.learning_rate, "seed": seed, "epochs_run": len(history),
            "best_epoch": best["epoch"], "best_validation_recall@50": best["validation_recall@50"],
            "weight_min": float(weights.min()), "weight_median": float(weights.median()),
            "weight_max": float(weights.max()), "checkpoint": str(checkpoint),
        }), flush=True)


if __name__ == "__main__":
    main()
