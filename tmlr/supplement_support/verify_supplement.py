#!/usr/bin/env python3
"""Verify anonymous TMLR supplement integrity and optionally strict-load all models."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_hashes(root: Path, manifest: dict[str, object]) -> list[dict[str, object]]:
    split = root / "data/manifests/silver_split.csv"
    expected_split = manifest["split_file_sha256"]
    if sha256(split) != expected_split:
        raise ValueError("Split-manifest SHA-256 does not match the provenance manifest")

    models = manifest["models"]
    if not isinstance(models, list) or len(models) != 10:
        raise ValueError("Expected exactly ten checkpoint records")
    for record in models:
        checkpoint = root / record["safetensors_path"]
        if sha256(checkpoint) != record["safetensors_sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {checkpoint}")
        if record["split_sha256"] != expected_split:
            raise ValueError(f"Checkpoint split mismatch: {checkpoint}")
    return models


def strict_load(root: Path, models: list[dict[str, object]]) -> None:
    try:
        from safetensors.torch import load_file
        from bgc_retrieval.model import ModelConfig, build_model
    except ImportError as exc:
        raise SystemExit(
            "Install the supplied requirements first: python -m pip install -r requirements.txt"
        ) from exc

    for record in models:
        checkpoint = root / record["safetensors_path"]
        config_path = checkpoint.parent / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))["model"]
        model = build_model(ModelConfig.from_dict(config))
        state = load_file(str(checkpoint))
        model.load_state_dict(state, strict=True)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        if parameter_count != record["parameter_count"]:
            raise ValueError(f"Parameter-count mismatch: {checkpoint}")
        print(f"strict-loaded {record['family']}/seed-{record['seed']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--load-models",
        action="store_true",
        help="strict-load every safetensors checkpoint after integrity verification",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "source/src"))
    manifest = json.loads(
        (root / "provenance/checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    models = verify_hashes(root, manifest)
    print(f"verified split manifest and {len(models)} checkpoint hashes")
    if args.load_models:
        strict_load(root, models)


if __name__ == "__main__":
    main()
