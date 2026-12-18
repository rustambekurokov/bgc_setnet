#!/usr/bin/env python3
"""Train and evaluate one locked family-disjoint cross-validation fold.

Long training is intentionally one fold/seed/architecture per invocation so it
can be scheduled, resumed by missing jobs, and audited without overwriting an
existing run.  All model selection uses the fold's validation partition.  Test
metrics are produced only by the ``evaluate`` action after checkpoints exist.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf_release/source/src"))
sys.path.insert(0, str(ROOT / "revision"))

from bgc_retrieval.artifacts import sha256_file  # noqa: E402
from bgc_retrieval.baselines import (  # noqa: E402
    cosine_scores,
    ensemble_scores,
    pfam_jaccard_scores,
    select_ensemble_alpha,
)
from bgc_retrieval.checkpoints import load_checkpoint  # noqa: E402
from bgc_retrieval.cli import _pfam_sets, _raw_esm_embeddings  # noqa: E402
from bgc_retrieval.data import BGCEmbeddingDataset, build_pfam_vocab  # noqa: E402
from bgc_retrieval.evaluation import evaluate_retrieval  # noqa: E402
from bgc_retrieval.model import ModelConfig, build_model  # noqa: E402
from bgc_retrieval.splits import load_split  # noqa: E402
from bgc_retrieval.training import encode_dataset, train_phase1, train_phase2  # noqa: E402
from metrics_v2 import revision_metrics  # noqa: E402


SEEDS = (20260810, 20260811, 20260812, 20260813, 20260814)
DEFAULT_MANIFEST_ROOT = ROOT / "revision/grouped_cv/manifests"
DEFAULT_RUN_ROOT = ROOT / "revision/grouped_cv/runs"
DEFAULT_ATLAS = ROOT / "community_atlas.csv"
DEFAULT_H5 = ROOT / "local_assets_move_me/misc/esm2_embeddings.h5"
ARTIFACTS = ROOT / "hf_release/artifacts"


def paths(run_root: Path, fold: int, architecture: str, seed: int) -> tuple[Path, Path]:
    base = run_root / f"fold-{fold:02d}" / architecture / f"seed-{seed}"
    return base / "phase1", base / "phase2"


def released_config(seed: int) -> dict[str, object]:
    path = ARTIFACTS / f"paper-v5-pfam_setnet-seed-{seed}-main/config.json"
    return json.loads(path.read_text())


def train_one(args: argparse.Namespace) -> None:
    if args.seed not in SEEDS:
        raise ValueError(f"Use a frozen evaluation seed: {SEEDS}")
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by --require-cuda; no long CPU fallback was started")
    split_path = args.manifest_root / f"fold-{args.fold:02d}.csv"
    assignments = load_split(split_path)
    train = assignments[assignments["split"].eq("train")].copy()
    validation = assignments[assignments["split"].eq("validation")].copy()
    vocabulary = build_pfam_vocab(args.atlas, train["bgc_id"])
    train_dataset = BGCEmbeddingDataset(args.h5, args.atlas, train, 1280, vocabulary)
    validation_dataset = BGCEmbeddingDataset(args.h5, args.atlas, validation, 1280, vocabulary)

    values = released_config(args.seed)
    model_values = dict(
        values["model"],
        architecture=args.architecture,
        pfam_vocab_size=len(vocabulary) + 2,
    )
    training = dict(values["training"], num_workers=args.num_workers)
    if args.phase1_epochs is not None:
        training["phase1_epochs"] = args.phase1_epochs
    if args.phase2_epochs is not None:
        training["phase2_epochs"] = args.phase2_epochs
    config = dict(
        values,
        model=model_values,
        training=training,
        cross_validation={
            "fold": args.fold,
            "seed": args.seed,
            "split": str(split_path.resolve()),
            "split_sha256": sha256_file(split_path),
            "phase1_selection": "training reconstruction loss, matching released protocol",
            "phase2_selection": "fold-specific validation Recall@50",
        },
    )
    phase1_dir, phase2_dir = paths(args.run_root, args.fold, args.architecture, args.seed)
    if phase1_dir.exists() or phase2_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run below {phase1_dir.parent}")
    phase1_dir.mkdir(parents=True)
    phase2_dir.mkdir(parents=True)
    for directory in (phase1_dir, phase2_dir):
        (directory / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        (directory / "pfam_vocab.json").write_text(
            json.dumps(vocabulary, indent=2, sort_keys=True) + "\n"
        )

    model_config = ModelConfig.from_dict(model_values)
    inputs = [args.atlas, args.h5]
    started = time.time()
    # Phase 1 follows the released campaign: it is self-supervised on training
    # BGCs and selected by reconstruction loss on that same training partition.
    phase1_checkpoint = train_phase1(
        build_model(model_config),
        model_config,
        train_dataset,
        train_dataset,
        split_path,
        inputs,
        phase1_dir,
        training,
        args.seed,
    )
    phase2_checkpoint = train_phase2(
        build_model(model_config),
        model_config,
        train_dataset,
        validation_dataset,
        validation,
        split_path,
        inputs,
        phase2_dir,
        training,
        args.seed,
        phase1_checkpoint,
    )
    history = json.loads((phase2_dir / "phase2_history.json").read_text())
    metadata = {
        "fold": args.fold,
        "seed": args.seed,
        "architecture": args.architecture,
        "split_sha256": sha256_file(split_path),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_available": torch.cuda.is_available(),
        "phase1_checkpoint": str(phase1_checkpoint.resolve()),
        "phase2_checkpoint": str(phase2_checkpoint.resolve()),
        "phase2_epochs_completed": len(history),
        "best_phase2_epoch": max(history, key=lambda row: row["validation_recall@50"])["epoch"],
        "best_validation_recall_at_50": max(row["validation_recall@50"] for row in history),
        "seconds": round(time.time() - started, 1),
    }
    (phase2_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


def load_embeddings(
    checkpoint: Path,
    architecture: str,
    split_path: Path,
    dataset: BGCEmbeddingDataset,
    vocabulary_size: int,
    workers: int,
) -> dict[str, torch.Tensor]:
    config = json.loads((checkpoint.parent / "config.json").read_text())
    values = dict(config["model"], architecture=architecture, pfam_vocab_size=vocabulary_size)
    model = build_model(ModelConfig.from_dict(values))
    load_checkpoint(checkpoint, model, split_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return encode_dataset(model, dataset, device, workers)


def evaluate_one(args: argparse.Namespace) -> None:
    split_path = args.manifest_root / f"fold-{args.fold:02d}.csv"
    assignments = load_split(split_path)
    train = assignments[assignments["split"].eq("train")]
    vocabulary = build_pfam_vocab(args.atlas, train["bgc_id"])
    dataset = BGCEmbeddingDataset(args.h5, args.atlas, assignments, 1280, vocabulary)
    domains = _pfam_sets(args.atlas)
    raw_mean, _ = _raw_esm_embeddings(dataset)

    pfam = lambda candidates, references: pfam_jaccard_scores(  # noqa: E731
        candidates, references, domains, "max"
    )
    raw = lambda candidates, references: cosine_scores(  # noqa: E731
        candidates, references, raw_mean, "max"
    )
    methods = {"pfam_jaccard_max": pfam, "raw_esm_mean_refmax": raw}
    checkpoints: dict[str, str] = {}
    learned: dict[str, object] = {}
    for architecture, method_name in (("setnet", "setnet_seq_refmax"), ("pfam_setnet", "setnet_pfam_refmax")):
        _, phase2_dir = paths(args.run_root, args.fold, architecture, args.seed)
        checkpoint = phase2_dir / "phase2_best.pt"
        if checkpoint.exists():
            encoded = load_embeddings(
                checkpoint, architecture, split_path, dataset, len(vocabulary) + 2, args.num_workers
            )
            scorer = lambda candidates, references, values=encoded: cosine_scores(  # noqa: E731
                candidates, references, values, "max"
            )
            methods[method_name] = scorer
            learned[method_name] = scorer
            checkpoints[method_name] = str(checkpoint.resolve())
        elif args.require_all_checkpoints:
            raise FileNotFoundError(checkpoint)

    evaluation = released_config(args.seed)["evaluation"]
    common = dict(
        reference_size=int(evaluation["reference_size"]),
        draws=args.draws or int(evaluation["query_draws"]),
        seed=int(evaluation["seed"]),
        recall_at=evaluation["recall_at"],
        ndcg_at=evaluation["ndcg_at"],
        metric_function=revision_metrics,
    )
    # The released evaluator has no metric-function hook.  Apply the revision
    # wrapper below so corrected first-hit MRR is calculated for every row.
    metric_function = common.pop("metric_function")
    import bgc_retrieval.evaluation as evaluation_module

    previous = evaluation_module.expected_tie_aware_metrics
    evaluation_module.expected_tie_aware_metrics = metric_function
    try:
        validation_methods = {"pfam": pfam, "raw": raw}
        for name, scorer in learned.items():
            validation_methods[name] = scorer
        for weight in evaluation["ensemble_alphas"]:
            weight = float(weight)
            validation_methods[f"fusion_raw_a{weight:.1f}"] = (
                lambda c, r, w=weight: ensemble_scores(raw(c, r), pfam(c, r), w)
            )
            if "setnet_pfam_refmax" in learned:
                validation_methods[f"ensemble_pfam_setnet_a{weight:.1f}"] = (
                    lambda c, r, w=weight: ensemble_scores(
                        learned["setnet_pfam_refmax"](c, r), pfam(c, r), w
                    )
                )
        validation = evaluate_retrieval(assignments, "validation", validation_methods, **common)

        fusion_rows = validation[validation["method"].str.startswith("fusion_raw_a")].copy()
        fusion_rows["alpha"] = fusion_rows["method"].str.replace("fusion_raw_a", "", regex=False).astype(float)
        fusion_alpha = select_ensemble_alpha(fusion_rows, "recall@50")
        methods["fusion_raw_esm_pfam"] = lambda c, r: ensemble_scores(  # noqa: E731
            raw(c, r), pfam(c, r), fusion_alpha
        )
        ensemble_alpha = None
        if "setnet_pfam_refmax" in learned:
            rows = validation[validation["method"].str.startswith("ensemble_pfam_setnet_a")].copy()
            rows["alpha"] = rows["method"].str.replace(
                "ensemble_pfam_setnet_a", "", regex=False
            ).astype(float)
            ensemble_alpha = select_ensemble_alpha(rows, "recall@50")
            methods["ensemble_pfam_setnet"] = lambda c, r: ensemble_scores(  # noqa: E731
                learned["setnet_pfam_refmax"](c, r), pfam(c, r), ensemble_alpha
            )
        test = evaluate_retrieval(assignments, "test", methods, **common)
    finally:
        evaluation_module.expected_tie_aware_metrics = previous

    output = args.run_root / f"fold-{args.fold:02d}" / "evaluation" / f"seed-{args.seed}"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {output}")
    output.mkdir(parents=True)
    validation.to_csv(output / "validation_selection.csv", index=False)
    test.to_csv(output / "query_results.csv", index=False)
    metadata = {
        "fold": args.fold,
        "seed": args.seed,
        "split_sha256": sha256_file(split_path),
        "methods": sorted(methods),
        "checkpoints": checkpoints,
        "reference_aggregation": "maximum for every reported method",
        "fusion_alpha_selected_on_validation": fusion_alpha,
        "ensemble_alpha_selected_on_validation": ensemble_alpha,
        "draws": common["draws"],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("train", "evaluate"):
        sub = subparsers.add_parser(action)
        sub.add_argument("--fold", type=int, required=True, choices=range(7))
        sub.add_argument("--seed", type=int, required=True)
        sub.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
        sub.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
        sub.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
        sub.add_argument("--h5", type=Path, default=DEFAULT_H5)
        sub.add_argument("--num-workers", type=int, default=4)
    train = subparsers.choices["train"]
    train.add_argument("--architecture", choices=("setnet", "pfam_setnet"), required=True)
    train.add_argument("--require-cuda", action="store_true")
    train.add_argument("--phase1-epochs", type=int, help="smoke tests only")
    train.add_argument("--phase2-epochs", type=int, help="smoke tests only")
    evaluate = subparsers.choices["evaluate"]
    evaluate.add_argument("--draws", type=int, help="smoke tests only")
    evaluate.add_argument("--require-all-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.action == "train":
        train_one(args)
    else:
        evaluate_one(args)


if __name__ == "__main__":
    main()
