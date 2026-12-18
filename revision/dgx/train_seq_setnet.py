#!/usr/bin/env python3
"""E6/E7: sequence-only BGC-SetNet (no Pfam input) with the released trainers.

Every setting is copied from the released paper-v5 run of the same seed; only
the architecture changes from ``pfam_setnet`` to ``setnet``. As in the
released CLI, Phase 1 monitors its loss on the training set, and Phase 2
early-stops on validation Recall@50. For E7, pass the full-length embeddings
with --h5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hf_release/source/src"))

import torch  # noqa: E402

from bgc_retrieval.data import BGCEmbeddingDataset, build_pfam_vocab  # noqa: E402
from bgc_retrieval.model import ModelConfig, build_model  # noqa: E402
from bgc_retrieval.splits import load_split  # noqa: E402
from bgc_retrieval.training import train_phase1, train_phase2  # noqa: E402

SEEDS = (20260810, 20260811, 20260812, 20260813, 20260814)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas", default=str(ROOT / "community_atlas.csv"))
    parser.add_argument("--h5", required=True)
    parser.add_argument("--split", default=str(ROOT / "hf_release/source/data/manifests/silver_split.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--tag", default="rev-setnet_seq")
    parser.add_argument("--run-root", default=str(ROOT / "revision/runs"))
    parser.add_argument("--phase1-epochs", type=int, help="override (smoke tests only)")
    parser.add_argument("--phase2-epochs", type=int, help="override (smoke tests only)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--architecture", default="setnet", help="setnet (sequence only) or pfam_setnet")
    args = parser.parse_args()
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)

    split_path = Path(args.split)
    assignments = load_split(split_path)
    train = assignments[assignments["split"] == "train"].copy()
    validation = assignments[assignments["split"] == "validation"].copy()
    vocab = build_pfam_vocab(args.atlas, train["bgc_id"])
    train_dataset = BGCEmbeddingDataset(args.h5, args.atlas, train, 1280, vocab)
    validation_dataset = BGCEmbeddingDataset(args.h5, args.atlas, validation, 1280, vocab)
    inputs = [Path(args.atlas), Path(args.h5)]

    for seed in args.seeds:
        released = json.loads(
            (ROOT / f"hf_release/artifacts/paper-v5-pfam_setnet-seed-{seed}-main/config.json").read_text()
        )
        model_values = dict(released["model"], architecture=args.architecture, pfam_vocab_size=len(vocab) + 2)
        training = dict(released["training"], num_workers=args.num_workers)
        if args.phase1_epochs:
            training["phase1_epochs"] = args.phase1_epochs
        if args.phase2_epochs:
            training["phase2_epochs"] = args.phase2_epochs
        values = dict(released, model=model_values, training=training,
                      data=dict(released["data"], embeddings_h5=str(args.h5), atlas_csv=str(args.atlas)))
        model_config = ModelConfig.from_dict(model_values)

        phase1_dir = Path(args.run_root) / f"{args.tag}-seed-{seed}-phase1"
        phase2_dir = Path(args.run_root) / f"{args.tag}-seed-{seed}-main"
        for directory in (phase1_dir, phase2_dir):
            directory.mkdir(parents=True, exist_ok=False)
            (directory / "config.json").write_text(json.dumps(values, indent=2, sort_keys=True))

        phase1 = train_phase1(
            build_model(model_config), model_config, train_dataset, train_dataset,
            split_path, inputs, phase1_dir, training, seed,
        )
        phase2 = train_phase2(
            build_model(model_config), model_config, train_dataset, validation_dataset, validation,
            split_path, inputs, phase2_dir, training, seed, phase1,
        )
        history = json.loads((phase2_dir / "phase2_history.json").read_text())
        best = max(history, key=lambda row: row["validation_recall@50"])
        print(json.dumps({"seed": seed, "phase2": str(phase2), "epochs": len(history),
                          "best_epoch": best["epoch"], "best_validation_recall@50": best["validation_recall@50"]}),
              flush=True)


if __name__ == "__main__":
    main()
