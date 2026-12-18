#!/usr/bin/env python3
"""E7: full-length ESM-2 embeddings for proteins longer than 1,022 residues.

The released embeddings mean-pool residues 1..1,022 only. For each longer
protein this script embeds overlapping 1,022-residue windows (stride 511),
averages every residue's final-layer representation over the windows that
cover it, then mean-pools all residues. Short proteins keep their released
vectors: the output is a copy of the released HDF5 with only the long entries
replaced. Before writing anything, the script re-embeds a sample of short
proteins and checks that it reproduces the released vectors.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import h5py
import numpy as np
import torch

MODEL = "esm2_t33_650M_UR50D"
LAYER = 33


def parse_fasta(path: Path) -> dict[str, str]:
    sequences: dict[str, list[str]] = {}
    current = None
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                current = line[1:]
                sequences[current] = []
            elif current is not None:
                sequences[current].append(line)
    return {key: "".join(value) for key, value in sequences.items()}


def window_starts(length: int, window: int, stride: int) -> list[int]:
    starts = list(range(0, max(1, length - window + 1), stride))
    if starts[-1] + window < length:
        starts.append(length - window)
    return starts


@torch.no_grad()
def embed(model, converter, sequence: str, window: int, stride: int, device, max_batch: int) -> np.ndarray:
    length = len(sequence)
    totals = torch.zeros(length, 1280, dtype=torch.float32, device=device)
    counts = torch.zeros(length, 1, dtype=torch.float32, device=device)
    starts = window_starts(length, window, stride) if length > window else [0]
    for offset in range(0, len(starts), max_batch):
        chunk = starts[offset:offset + max_batch]
        data = [(str(start), sequence[start:start + window]) for start in chunk]
        _, _, tokens = converter(data)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            representations = model(tokens.to(device), repr_layers=[LAYER])["representations"][LAYER]
        for row, start in enumerate(chunk):
            size = len(data[row][1])
            totals[start:start + size] += representations[row, 1:size + 1].float()
            counts[start:start + size] += 1
    return (totals / counts).mean(dim=0).cpu().numpy()


def load_esm(weights: str | None):
    """ESM-2 650M via the fair-esm package (same weights as the released torch-hub pipeline)."""
    import esm

    if weights:
        return esm.pretrained.load_model_and_alphabet_local(weights)
    return esm.pretrained.esm2_t33_650M_UR50D()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", help="local esm2_t33_650M_UR50D.pt (default: download)")
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--h5-in", required=True)
    parser.add_argument("--h5-out", required=True)
    parser.add_argument("--window", type=int, default=1022)
    parser.add_argument("--stride", type=int, default=511)
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--check-short", type=int, default=32)
    parser.add_argument("--limit", type=int, help="embed only this many long proteins (smoke tests)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = load_esm(args.weights)
    model = model.eval().to(device)
    if device.type == "cuda":
        model = model.half()
    converter = alphabet.get_batch_converter()
    print("torch", torch.__version__, "device", device, flush=True)

    sequences = parse_fasta(Path(args.fasta))
    with h5py.File(args.h5_in, "r") as released:
        keys = set(released.keys())
        short = sorted(key for key, seq in sequences.items() if key in keys and len(seq) <= args.window)
        sample = random.Random(0).sample(short, min(args.check_short, len(short)))
        worst = 0.0
        for key in sample:
            ours = embed(model, converter, sequences[key], args.window, args.stride, device, args.max_batch)
            theirs = released[key][()].astype(np.float32)
            cosine = float(ours @ theirs / (np.linalg.norm(ours) * np.linalg.norm(theirs)))
            worst = max(worst, 1.0 - cosine)
        print(f"short-protein check: max (1 - cosine) vs released = {worst:.2e} over {len(sample)}", flush=True)
        if worst > 1e-3:
            raise RuntimeError("Re-embedding does not reproduce the released vectors; stop and investigate")

    long_ids = sorted(key for key, seq in sequences.items() if key in keys and len(seq) > args.window)
    if args.limit:
        long_ids = long_ids[:args.limit]
    output = Path(args.h5_out)
    done_path = output.with_suffix(".done.txt")
    if not output.exists():
        shutil.copyfile(args.h5_in, output)
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    started = time.time()
    with h5py.File(output, "r+") as handle, done_path.open("a") as log:
        for index, key in enumerate(long_ids):
            if key in done:
                continue
            vector = embed(model, converter, sequences[key], args.window, args.stride, device, args.max_batch)
            del handle[key]
            handle.create_dataset(key, data=vector.astype(np.float16))
            log.write(key + "\n")
            if index % 200 == 0:
                handle.flush()
                log.flush()
                print(f"{index + 1}/{len(long_ids)} long proteins, {time.time() - started:.0f}s", flush=True)
    summary = {"long_proteins": len(long_ids), "window": args.window, "stride": args.stride,
               "short_check_max_one_minus_cosine": worst, "seconds": round(time.time() - started, 1)}
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
