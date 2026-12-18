"""Checks for revision metrics. Run: revision/.venv/bin/python revision/test_metrics_v2.py"""

from __future__ import annotations

import itertools
import math
import random

from metrics_v2 import expected_first_hit_reciprocal_rank, revision_metrics


def brute_force_first_hit(scores: dict[str, float], relevant: set[str]) -> float:
    """Average first-hit RR over every ordering consistent with the scores."""
    blocks: dict[float, list[str]] = {}
    for identifier, score in scores.items():
        blocks.setdefault(score, []).append(identifier)
    ordered = [blocks[key] for key in sorted(blocks, reverse=True)]
    values = []
    for permutation in itertools.product(*(itertools.permutations(block) for block in ordered)):
        ranking = [identifier for block in permutation for identifier in block]
        values.append(next(1.0 / (rank + 1) for rank, item in enumerate(ranking) if item in relevant))
    return sum(values) / len(values)


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-12)


def test_no_ties() -> None:
    scores = {"a": 3.0, "b": 2.0, "c": 1.0}
    assert close(expected_first_hit_reciprocal_rank(scores, {"b"}), 0.5)
    metrics = revision_metrics(scores, {"a", "c"}, recall_at=(1,), ndcg_at=())
    assert close(metrics["mrr_first"], 1.0)
    assert close(metrics["mean_rr_all_positives"], (1 + 1 / 3) / 2)


def test_ties() -> None:
    assert close(expected_first_hit_reciprocal_rank({"a": 1, "b": 1, "c": 0}, {"a"}), 0.75)
    assert close(expected_first_hit_reciprocal_rank({"a": 1, "b": 1, "c": 0}, {"a", "b"}), 1.0)
    prior = {"x": 2, "a": 1, "b": 1, "c": 1}
    assert close(expected_first_hit_reciprocal_rank(prior, {"a"}), (1 / 2 + 1 / 3 + 1 / 4) / 3)
    assert close(expected_first_hit_reciprocal_rank({"a": 1, "b": 1, "c": 1}, {"a", "b"}), 2 / 3 + 1 / 6)


def test_against_brute_force() -> None:
    generator = random.Random(0)
    for _ in range(300):
        size = generator.randint(2, 7)
        scores = {f"g{i}": float(generator.randint(0, 2)) for i in range(size)}
        relevant = set(generator.sample(sorted(scores), generator.randint(1, size)))
        assert close(expected_first_hit_reciprocal_rank(scores, relevant), brute_force_first_hit(scores, relevant))


def test_perfect_ranking_matches_released_pattern() -> None:
    # Released families with MAP = 1 show mrr = H(n)/n; standard MRR must be 1.
    n_relevant = 85
    scores = {f"p{i}": 1000.0 - i for i in range(n_relevant)}
    scores.update({f"n{i}": -float(i) for i in range(349)})
    metrics = revision_metrics(scores, {f"p{i}" for i in range(n_relevant)})
    harmonic = sum(1 / k for k in range(1, n_relevant + 1))
    assert close(metrics["mean_rr_all_positives"], harmonic / n_relevant)
    assert close(metrics["mrr_first"], 1.0)
    assert close(metrics["recall@50"], 50 / n_relevant)
    assert close(metrics["recall_norm@50"], 1.0)


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_"):
            function()
            print(f"ok  {name}")
