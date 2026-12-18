"""Revision metrics: the original tie-aware metrics plus corrected definitions.

The released ``expected_tie_aware_metrics`` reports ``mrr`` as the mean of
1/rank over *all* relevant items. That is not the standard first-hit MRR, so
the revision renames it ``mean_rr_all_positives`` and adds:

* ``mrr_first``: expected 1/rank of the first relevant item, exact under
  uniformly random ordering within tied scores.
* ``recall_norm@k``: expected hits in the top k divided by min(k, n_relevant),
  so families with more than k positives can reach 1.0.

All original keys are returned unchanged so released numbers can be
reproduced exactly as a regression check.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hf_release/source/src"))

from bgc_retrieval.metrics import _score_groups, expected_tie_aware_metrics  # noqa: E402


def expected_first_hit_reciprocal_rank(
    scores: Mapping[str, float], relevant_ids: Iterable[str]
) -> float:
    relevant = set(relevant_ids)
    prior_items = 0
    for _, identifiers in _score_groups(scores):
        size = len(identifiers)
        hits = sum(identifier in relevant for identifier in identifiers)
        if hits:
            # First relevant position J within the tie block, uniform ordering:
            # P(J = j) = C(size - j, hits - 1) / C(size, hits).
            total = math.comb(size, hits)
            return sum(
                math.comb(size - j, hits - 1) / total / (prior_items + j)
                for j in range(1, size - hits + 2)
            )
        prior_items += size
    raise ValueError("At least one relevant candidate is required")


def revision_metrics(
    scores: Mapping[str, float],
    relevant_ids: Iterable[str],
    recall_at: Sequence[int] = (10, 50, 100),
    ndcg_at: Sequence[int] = (10, 50, 100),
) -> dict[str, float]:
    relevant = set(relevant_ids)
    metrics = expected_tie_aware_metrics(scores, relevant, recall_at, ndcg_at)
    metrics["mean_rr_all_positives"] = metrics["mrr"]
    metrics["mrr_first"] = expected_first_hit_reciprocal_rank(scores, relevant)
    n_relevant = len(relevant)
    for cutoff in recall_at:
        effective = min(int(cutoff), len(scores))
        hits = metrics[f"recall@{cutoff}"] * n_relevant
        metrics[f"recall_norm@{cutoff}"] = hits / min(effective, n_relevant)
    return metrics
