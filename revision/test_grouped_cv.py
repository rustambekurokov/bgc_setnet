from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("grouped_cv_build", ROOT / "revision/grouped_cv_build.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
ANALYZE_SPEC = importlib.util.spec_from_file_location("grouped_cv_analyze", ROOT / "revision/grouped_cv_analyze.py")
ANALYZE = importlib.util.module_from_spec(ANALYZE_SPEC)
assert ANALYZE_SPEC.loader is not None
ANALYZE_SPEC.loader.exec_module(ANALYZE)


def test_holm_known_values() -> None:
    adjusted = ANALYZE.holm_step_down(np.array([0.01, 0.04, 0.03]))
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


def test_holm_is_monotonic_and_capped() -> None:
    adjusted = ANALYZE.holm_step_down(np.array([0.9, 0.99, 1.0]))
    assert np.all((adjusted >= 0.0) & (adjusted <= 1.0))
    sorted_adjusted = adjusted[np.argsort([0.9, 0.99, 1.0])]
    assert np.all(np.diff(sorted_adjusted) >= 0.0)
    np.testing.assert_allclose(adjusted, [1.0, 1.0, 1.0])


def toy_census() -> pd.DataFrame:
    rows = []
    for index in range(35):
        rows.append({"group_id": f"E{index:02d}", "n_bgcs": 5 + index, "eligible_for_retrieval": True})
    for index in range(14):
        rows.append({"group_id": f"I{index:02d}", "n_bgcs": 3 + index % 2, "eligible_for_retrieval": False})
    return pd.DataFrame(rows)


def test_balanced_buckets_are_deterministic_and_stratified() -> None:
    first = MODULE.balanced_buckets(toy_census(), folds=7, seed=11)
    second = MODULE.balanced_buckets(toy_census(), folds=7, seed=11)
    pd.testing.assert_frame_equal(first, second)
    counts = first.groupby(["bucket", "eligible_for_retrieval"]).size().unstack(fill_value=0)
    assert set(counts[True]) == {5}
    assert set(counts[False]) == {2}


def test_fold_manifest_has_no_family_leakage_and_rotates_once() -> None:
    census = toy_census()
    allocation = MODULE.balanced_buckets(census, folds=7, seed=11)
    rows = []
    for row in census.itertuples(index=False):
        for member in range(row.n_bgcs):
            rows.append({
                "bgc_id": f"{row.group_id}_{member}", "mibig_reference_id": row.group_id,
                "group_id": row.group_id, "label_tier": "silver", "split": "train",
            })
    frozen = pd.DataFrame(rows)
    test_counts = {group: 0 for group in census["group_id"]}
    for fold in range(7):
        manifest = MODULE.build_fold_manifest(frozen, allocation, fold, 7)
        assert manifest.groupby("group_id")["split"].nunique().max() == 1
        assert set(manifest["split"]) == {"train", "validation", "test"}
        for group in manifest.loc[manifest["split"].eq("test"), "group_id"].unique():
            test_counts[group] += 1
    assert set(test_counts.values()) == {1}
