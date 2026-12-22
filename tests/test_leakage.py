"""Leakage-guard tests for evaluate.py (FD-01)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from evaluate import (
    assert_disjoint_groups,
    assign_company_groups,
    deduplicate_exact,
    make_synthetic_smoke_df,
    merge_neardup_groups,
    run_evaluation,
)


def test_deduplicate_exact_removes_duplicates():
    df = pd.DataFrame({"text_all": ["hello world", " hello world ", "different posting"]})
    out = deduplicate_exact(df)
    assert len(out) == 2


def test_empty_company_profiles_get_unique_groups():
    df = pd.DataFrame({"company_profile": ["", "   ", None, "Acme Inc", "  acme   inc "]})
    groups = assign_company_groups(df)
    # First three empty/blank rows must all have distinct group IDs
    assert len(set(groups[:3])) == 3
    # Normalized identical non-empty profiles must share a group ID
    assert groups[3] == groups[4]


def test_assert_disjoint_groups_detects_overlap():
    groups = np.array(["a", "a", "b", "c"], dtype=object)
    assert_disjoint_groups(groups, np.array([0, 1]), np.array([2, 3]))
    with pytest.raises(AssertionError, match="Group leakage"):
        assert_disjoint_groups(groups, np.array([0, 2]), np.array([1, 3]))


def test_grouped_folds_have_disjoint_groups():
    df = make_synthetic_smoke_df(n_rows=180, seed=7)
    dedup_df = deduplicate_exact(df)
    groups = assign_company_groups(dedup_df)
    y = dedup_df["fraudulent"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, va in sgkf.split(dedup_df, y, groups):
        assert_disjoint_groups(groups, tr, va)


def test_neardup_merge_joins_similar_texts_across_companies():
    df = pd.DataFrame(
        {
            "company_profile": ["Company Alpha", "Company Beta", "Unrelated Gamma"],
            "text_all": [
                "Senior python backend engineer building microservices with flask docker kubernetes",
                "Senior python backend engineer building microservices with flask docker kubernetes today",
                "Bakery chef kneading sourdough bread pastries ovens flour butter sugar",
            ],
        }
    )
    base = assign_company_groups(df)
    assert base[0] != base[1]
    merged, stats = merge_neardup_groups(df, base, threshold=0.80)
    assert merged[0] == merged[1]
    assert merged[0] != merged[2]
    assert stats["groups_after"] < stats["groups_before"]


def test_smoke_evaluation_writes_outputs(tmp_path):
    out_json = tmp_path / "eval.json"
    out_md = tmp_path / "EVAL.md"
    report = run_evaluation(
        data_path=str(tmp_path / "missing.csv"),
        output_json=str(out_json),
        output_md=str(out_md),
        smoke=True,
        n_boot=20,
    )
    assert report["mode"] == "smoke"
    assert out_json.exists()
    assert out_md.exists()
    assert "unique rows x 1 repetitions" in report["stages"][0]["n_display"]
