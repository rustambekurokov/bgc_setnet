#!/usr/bin/env python3
"""TMLR revision evaluation (experiments E1-E3, plus E4/E6/E7 checkpoints when given).

For each released seed this script first reproduces the released query-level
test metrics, then adds the corrected metrics (first-hit MRR, normalized
recall), matched max-over-references aggregation for embedding methods, and a
direct raw-ESM + Pfam Jaccard fusion whose weight is chosen on validation with
the released alpha-selection rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf_release/source/src"))
sys.path.insert(0, str(ROOT / "revision"))

import bgc_retrieval.evaluation as evaluation_module  # noqa: E402
from bgc_retrieval.baselines import (  # noqa: E402
    cosine_scores,
    ensemble_scores,
    pfam_jaccard_scores,
    select_ensemble_alpha,
    weighted_pfam_jaccard_scores,
)
from bgc_retrieval.checkpoints import load_checkpoint  # noqa: E402
from bgc_retrieval.cli import _pfam_sets, _raw_esm_embeddings  # noqa: E402
from bgc_retrieval.config import load_config  # noqa: E402
from bgc_retrieval.data import BGCEmbeddingDataset, build_pfam_vocab  # noqa: E402
from bgc_retrieval.model import ModelConfig, build_model  # noqa: E402
from bgc_retrieval.splits import load_split  # noqa: E402
from bgc_retrieval.training import encode_dataset  # noqa: E402
from metrics_v2 import revision_metrics  # noqa: E402

# evaluate_retrieval looks the metric function up at call time, so this adds the
# revision metrics while leaving every released key unchanged.
evaluation_module.expected_tie_aware_metrics = revision_metrics
evaluate_retrieval = evaluation_module.evaluate_retrieval

SEEDS = (20260810, 20260811, 20260812, 20260813, 20260814)
ARTIFACTS = ROOT / "hf_release/artifacts"
REGRESSION_METRICS = ("recall@50", "mrr", "map", "ndcg@50")
VALIDATED_METHODS = {"ensemble", "fusion_raw_esm_pfam"}
Scorer = Callable[[list[str], list[str]], dict[str, float]]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def last_call_cache(function: Scorer) -> Scorer:
    """Reuse a score dictionary across methods scored on the same draw."""
    state: dict[str, object] = {"key": None, "value": None}

    def wrapper(candidates: list[str], references: list[str]) -> dict[str, float]:
        key = tuple(references)
        if state["key"] != key:
            state["key"], state["value"] = key, function(candidates, references)
        return state["value"]  # type: ignore[return-value]

    return wrapper


def load_model(checkpoint: Path, model_values: dict, vocab_size: int, split_path: Path) -> torch.nn.Module:
    values = dict(model_values)
    values["pfam_vocab_size"] = vocab_size
    model = build_model(ModelConfig.from_dict(values))
    load_checkpoint(checkpoint, model, split_path)
    return model.eval()


def weighted_scorer(checkpoint: Path, vocab: dict[str, int], pfams: dict, split_path: Path) -> Scorer:
    run_config = json.loads((checkpoint.parent / "config.json").read_text())
    model = load_model(checkpoint, run_config["model"], len(vocab) + 2, split_path)
    weights = model.domain_weights().detach().cpu().tolist()
    by_token = {token: float(weights[index]) for token, index in vocab.items() if index < len(weights)}
    unknown = float(weights[1])
    return lambda c, r: weighted_pfam_jaccard_scores(c, r, pfams, by_token, unknown, "max")


def select_weight(validation: pd.DataFrame, prefix: str, primary: str) -> float:
    rows = validation[validation["method"].str.startswith(prefix)].copy()
    rows["alpha"] = rows["method"].str.replace(prefix, "", regex=False).astype(float)
    return select_ensemble_alpha(rows, primary)


def regression_check(test: pd.DataFrame, released_csv: Path, mapping: dict[str, str]) -> dict[str, float]:
    """Max absolute difference from released query-level metrics, per method."""
    mapping = {name: released for name, released in mapping.items() if name in set(test["method"])}
    if not released_csv.exists():
        return {name: float("nan") for name in mapping}
    released = pd.read_csv(released_csv)
    differences = {}
    for revision_name, released_name in mapping.items():
        ours = test[test["method"] == revision_name].set_index(["group_id", "draw"])
        theirs = released[released["method"] == released_name].set_index(["group_id", "draw"])
        common = ours.index.intersection(theirs.index)
        if len(common) != len(ours):
            raise ValueError(f"{revision_name}: {len(ours) - len(common)} draws missing from released results")
        delta = (ours.loc[common, list(REGRESSION_METRICS)] - theirs.loc[common, list(REGRESSION_METRICS)]).abs()
        differences[revision_name] = float(delta.to_numpy().max())
    return differences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "revision/configs/revision.yaml"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--draws", type=int, help="override query draws (smoke tests only)")
    parser.add_argument("--methods", help="comma-separated subset of test methods (pfam_jaccard_max is always kept)")
    parser.add_argument("--exclude", help="CSV with a bgc_id column; these BGCs are removed before evaluation")
    parser.add_argument("--weighted-template", help="retrained weighted-Pfam checkpoint, with {seed}")
    parser.add_argument("--seq-template", help="sequence-only SetNet checkpoint, with {seed}")
    parser.add_argument("--pfam-template", help="replacement Pfam-augmented SetNet checkpoint, with {seed} (E7b)")
    parser.add_argument("--h5", help="alternative embeddings file (E7 full-length ESM)")
    parser.add_argument("--suffix", default="", help="appended to every method name except pfam_jaccard_max")
    parser.add_argument("--out", default=str(ROOT / "revision/runs/eval_v2"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    wanted = set(args.methods.split(",")) | {"pfam_jaccard_max"} if args.methods else None

    config = load_config(args.config)
    atlas = config.resolve_path("data", "atlas_csv")
    h5 = Path(args.h5) if args.h5 else config.resolve_path("data", "embeddings_h5")
    split_path = config.resolve_path("project", "manifest_root") / "silver_split.csv"
    assignments = load_split(split_path)
    # The vocabulary must come from the full training split so released
    # checkpoints keep their token indices even when BGCs are excluded.
    vocab = build_pfam_vocab(atlas, assignments.loc[assignments["split"].eq("train"), "bgc_id"])
    if args.exclude:
        drop = set(pd.read_csv(args.exclude)["bgc_id"].astype(str))
        assignments = assignments[~assignments["bgc_id"].astype(str).isin(drop)].reset_index(drop=True)
        print(f"excluded {len(drop)} BGCs; {len(assignments)} remain", flush=True)
    started = time.time()
    dataset = BGCEmbeddingDataset(h5, atlas, assignments, 1280, vocab)
    pfams = _pfam_sets(atlas)
    raw_mean, _ = _raw_esm_embeddings(dataset)
    print(f"loaded {len(dataset)} BGCs and raw ESM in {time.time() - started:.0f}s", flush=True)

    for seed in args.seeds:
        seed_started = time.time()
        output = Path(args.out) / f"seed-{seed}"
        output.mkdir(parents=True, exist_ok=False)
        run = ARTIFACTS / f"paper-v5-pfam_setnet-seed-{seed}-main"
        run_config = json.loads((run / "config.json").read_text())
        evaluation = run_config["evaluation"]
        draws = args.draws or int(evaluation["query_draws"])
        common = dict(
            reference_size=int(evaluation["reference_size"]), draws=draws, seed=int(evaluation["seed"]),
            recall_at=evaluation["recall_at"], ndcg_at=evaluation["ndcg_at"],
        )
        pfam_checkpoint = Path(args.pfam_template.format(seed=seed)) if args.pfam_template else run / "phase2_best.pt"
        pfam_model = json.loads((pfam_checkpoint.parent / "config.json").read_text())["model"]
        setnet = load_model(pfam_checkpoint, pfam_model, len(vocab) + 2, split_path)
        learned = encode_dataset(setnet, dataset, torch.device("cpu"), 0)

        pfam_max = last_call_cache(lambda c, r: pfam_jaccard_scores(c, r, pfams, "max"))
        setnet_mean = last_call_cache(lambda c, r: cosine_scores(c, r, learned, "mean"))
        raw = last_call_cache(lambda c, r: cosine_scores(c, r, raw_mean, "mean"))

        alpha = beta = None
        validation = None
        if wanted is None or wanted & VALIDATED_METHODS:
            validation_methods: dict[str, Scorer] = {"pfam_jaccard": pfam_max, "setnet": setnet_mean}
            for weight in evaluation["ensemble_alphas"]:
                weight = float(weight)
                validation_methods[f"ensemble_a{weight:.1f}"] = (
                    lambda c, r, w=weight: ensemble_scores(setnet_mean(c, r), pfam_max(c, r), w)
                )
                validation_methods[f"fusion_b{weight:.1f}"] = (
                    lambda c, r, w=weight: ensemble_scores(raw(c, r), pfam_max(c, r), w)
                )
            validation = evaluate_retrieval(assignments, "validation", validation_methods, **common)
            alpha = select_weight(validation, "ensemble_a", evaluation["primary_metric"])
            beta = select_weight(validation, "fusion_b", evaluation["primary_metric"])
        released_meta = json.loads(
            (ARTIFACTS / f"paper-v5-pfam_setnet-seed-{seed}-evaluation/metadata.json").read_text()
        )

        methods: dict[str, Scorer] = {
            "pfam_jaccard_max": pfam_max,
            "pfam_jaccard_mean": lambda c, r: pfam_jaccard_scores(c, r, pfams, "mean"),
            "raw_esm_mean": raw,
            "raw_esm_mean_refmax": lambda c, r: cosine_scores(c, r, raw_mean, "max"),
            "setnet_pfam": setnet_mean,
            "setnet_pfam_refmax": lambda c, r: cosine_scores(c, r, learned, "max"),
            "ensemble": lambda c, r: ensemble_scores(setnet_mean(c, r), pfam_max(c, r), alpha),
            "fusion_raw_esm_pfam": lambda c, r: ensemble_scores(raw(c, r), pfam_max(c, r), beta),
        }
        v6_checkpoint = ARTIFACTS / f"paper-v6-weighted_pfam-seed-{seed}-main/phase2_best.pt"
        methods["weighted_pfam_v6"] = weighted_scorer(v6_checkpoint, vocab, pfams, split_path)
        checkpoints = {"setnet_pfam": str(pfam_checkpoint), "weighted_pfam_v6": str(v6_checkpoint)}
        if args.weighted_template:
            path = Path(args.weighted_template.format(seed=seed))
            methods["weighted_pfam_retrained"] = weighted_scorer(path, vocab, pfams, split_path)
            checkpoints["weighted_pfam_retrained"] = str(path)
        if args.seq_template:
            path = Path(args.seq_template.format(seed=seed))
            seq_config = json.loads((path.parent / "config.json").read_text())
            seq_model = load_model(path, seq_config["model"], len(vocab) + 2, split_path)
            seq_learned = encode_dataset(seq_model, dataset, torch.device("cpu"), 0)
            methods["setnet_seq"] = lambda c, r: cosine_scores(c, r, seq_learned, "mean")
            methods["setnet_seq_refmax"] = lambda c, r: cosine_scores(c, r, seq_learned, "max")
            checkpoints["setnet_seq"] = str(path)
        if wanted is not None:
            unknown = wanted.difference(methods)
            if unknown:
                raise ValueError(f"Unknown methods requested: {sorted(unknown)}")
            methods = {name: scorer for name, scorer in methods.items() if name in wanted}

        test = evaluate_retrieval(assignments, "test", methods, **common)
        if args.suffix:
            renamed = test["method"] != "pfam_jaccard_max"
            test.loc[renamed, "method"] = test.loc[renamed, "method"] + args.suffix
        regression: dict[str, float] = {}
        if not args.exclude and not args.h5 and not args.pfam_template:
            released_name = f"ensemble_validation_alpha_{float(released_meta['selected_alpha']):.1f}"
            regression = regression_check(
                test,
                ARTIFACTS / f"paper-v5-pfam_setnet-seed-{seed}-evaluation/query_results.csv",
                {"pfam_jaccard_max": "pfam_jaccard_max", "pfam_jaccard_mean": "pfam_jaccard_mean",
                 "raw_esm_mean": "raw_esm_mean", "setnet_pfam": "setnet", "ensemble": released_name},
            )
            regression.update(regression_check(
                test,
                ARTIFACTS / f"paper-v6-weighted_pfam-seed-{seed}-evaluation/query_results.csv",
                {"weighted_pfam_v6": "weighted_pfam_jaccard"},
            ))

        test.to_csv(output / "query_results.csv", index=False)
        if validation is not None:
            selection = validation.groupby("method")[[evaluation["primary_metric"], "mrr_first", "map"]].mean()
            selection.reset_index().to_csv(output / "validation_selection.csv", index=False)
        metadata = {
            "seed": seed, "draws": draws, "evaluation_seed": int(evaluation["seed"]),
            "alpha": alpha, "alpha_released": float(released_meta["selected_alpha"]),
            "alpha_matches_release": None if alpha is None else alpha == float(released_meta["selected_alpha"]),
            "fusion_beta": beta, "regression_max_abs_diff": regression,
            "methods": sorted(methods), "excluded_bgcs": args.exclude,
            "split_sha256": sha256(split_path), "embeddings": str(h5), "checkpoints": checkpoints,
            "seconds": round(time.time() - seed_started, 1),
        }
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
        print(json.dumps({k: metadata[k] for k in ("seed", "alpha", "alpha_matches_release", "fusion_beta",
                                                   "regression_max_abs_diff", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
