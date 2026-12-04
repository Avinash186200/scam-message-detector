"""The committed results must come from the code: rerun the deterministic methods and compare.

The embedding row needs the real model, so it is not rerun here; see docs/walkthrough.md.
"""

import json
from pathlib import Path

import pytest

from scamdetect.report import run

COMMITTED = Path(__file__).resolve().parents[1] / "results" / "metrics.json"
FIELDS = ("threshold_tuned_on_train",)
REPORT_FIELDS = ("macro_f1", "fn", "fp", "confusion", "by_language", "bootstrap_95")


@pytest.fixture(scope="module")
def fresh():
    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    c = committed["cost"]
    d = committed["data"]
    res = run(
        ("rules", "tfidf", "llm"),
        variants=d["variants_per_template"],
        seed=d["seed"],
        cost_fn=c["false_negative"],
        cost_fp=c["false_positive"],
    )
    return committed, res


def test_data_summary_matches(fresh):
    committed, res = fresh
    assert res["data"] == committed["data"]


@pytest.mark.parametrize("method", ["rules", "tfidf", "llm"])
def test_method_results_match(fresh, method):
    committed, res = fresh
    old, new = committed["methods"][method], res["methods"][method]
    for f in FIELDS:
        assert new[f] == old[f]
    for split_key in ("test_at_0.5", "test_at_tuned"):
        for f in REPORT_FIELDS:
            assert new[split_key][f] == old[split_key][f], (method, split_key, f)


def test_per_language_thresholds_match(fresh):
    committed, res = fresh
    old = committed["methods"]["tfidf"]["per_language_threshold"]
    new = res["methods"]["tfidf"]["per_language_threshold"]
    for f in (
        "thresholds_tuned_on_train",
        "fold_thresholds",
        "language_detection_accuracy",
        "vs_global_paired_bootstrap_95",
    ):
        assert new[f] == old[f], f
    for f in REPORT_FIELDS:
        assert new["test"][f] == old["test"][f], f


def test_mock_llm_equals_rules_by_construction(fresh):
    _, res = fresh
    assert res["methods"]["llm"]["test_at_tuned"]["confusion"] == res["methods"]["rules"]["test_at_tuned"]["confusion"]


def test_calibration_section_matches(fresh):
    committed, res = fresh
    assert committed["calibration"] == res["calibration"] == "none"
    old = committed["methods"]["tfidf"]["calibration"]
    new = res["methods"]["tfidf"]["calibration"]
    assert set(new) == set(old) == {"none", "isotonic", "sigmoid"}
    for kind in old:
        for f in (
            "threshold_tuned_on_train",
            "fold_thresholds",
            "fold_thresholds_on_test",
            "at_cost_implied_threshold",
            "test_false_alarm_rate",
            "test_scores_bootstrap_95",
            "brier",
            "ece",
        ):
            assert new[kind][f] == old[kind][f], (kind, f)
        if kind != "none":
            # The README's "never worse" and paired-draw shares rest on this.
            f = "vs_none_paired_bootstrap_95"
            assert new[kind][f] == old[kind][f], (kind, f)
        for f in REPORT_FIELDS:
            assert new[kind]["test"][f] == old[kind]["test"][f], (kind, f)
