import dataclasses
import json

import numpy as np
import pytest

from scamdetect import evaluate as ev
from scamdetect.cli import main
from scamdetect.evaluate import (
    Calibrator,
    best_threshold,
    brier,
    cross_fit_calibrated,
    ece,
    evaluate_method,
    grouped_folds,
    out_of_fold,
)
from scamdetect.generate import generate, split
from scamdetect.models import TfidfLogReg
from scamdetect.rules import RuleClassifier


@pytest.fixture(scope="module")
def msgs():
    return generate(variants_per_template=3)


@pytest.fixture(scope="module")
def train_oof(msgs):
    train = split(msgs, "train")
    return train, np.array([m.y for m in train]), np.array(out_of_fold(TfidfLogReg, train))


def test_brier_and_ece_by_hand():
    assert brier([1, 0], [1.0, 0.0]) == 0.0
    assert brier([1, 0], [0.5, 0.5]) == pytest.approx(0.25)
    # one bin holds every score: |mean score - share of scams| = |0.55 - 0.5|
    assert ece([1, 0, 1, 0], [0.5, 0.5, 0.6, 0.6]) == pytest.approx(0.05)
    assert ece([1, 1, 0, 0], [1.0, 1.0, 0.0, 0.0]) == 0.0


@pytest.mark.parametrize("kind", ["isotonic", "sigmoid"])
def test_calibrator_is_monotone_and_bounded(train_oof, kind):
    _, y, p = train_oof
    cal = Calibrator(kind).fit(p, y)
    grid = np.linspace(0, 1, 501)
    out = cal.transform(grid)
    assert np.all(np.diff(out) >= -1e-12)
    assert out.min() >= 0.0 and out.max() <= 1.0
    # monotone, so it never reorders the training scores either
    order = np.argsort(p, kind="stable")
    assert np.all(np.diff(cal.transform(p[order])) >= -1e-12)


def test_none_is_identity_and_unknown_kind_is_rejected(train_oof):
    _, y, p = train_oof
    assert np.array_equal(Calibrator("none").fit(p, y).transform(p), p)
    assert np.array_equal(cross_fit_calibrated("none", y, p, []), p)
    with pytest.raises(ValueError):
        Calibrator("beta")
    with pytest.raises(RuntimeError):
        Calibrator("isotonic").transform(p)


@pytest.mark.parametrize("kind", ["isotonic", "sigmoid"])
def test_cross_fit_never_uses_a_folds_own_labels(train_oof, kind):
    train, y, p = train_oof
    folds = grouped_folds(train)
    base = cross_fit_calibrated(kind, y, p, folds)
    for va in folds:
        y2 = y.copy()
        y2[va] = 1 - y2[va]  # flip every label in this fold
        again = cross_fit_calibrated(kind, y2, p, folds)
        assert np.array_equal(again[va], base[va])
        assert not np.array_equal(again, base)  # the other folds do move, so the check has teeth


def test_calibrators_are_fit_on_train_out_of_fold_scores_only(msgs, train_oof, monkeypatch):
    train, y_tr, p_oof = train_oof
    test = split(msgs, "test")
    folds = grouped_folds(train)
    seen = []
    real_fit = Calibrator.fit

    def spy(self, p, y):
        seen.append((self.kind, np.asarray(p, dtype=float), np.asarray(y)))
        return real_fit(self, p, y)

    monkeypatch.setattr(Calibrator, "fit", spy)
    res, _ = evaluate_method(
        "tfidf", TfidfLogReg, msgs, leakage_check=False, calibration="isotonic", compare_calibration=True
    )
    assert seen
    allowed = [(p_oof, y_tr)]
    for va in folds:
        rest = np.ones(len(train), dtype=bool)
        rest[va] = False
        allowed.append((p_oof[rest], y_tr[rest]))
    for _, p, y in seen:
        assert len(p) < len(train) + len(test)
        assert any(np.array_equal(p, ap) and np.array_equal(y, ay) for ap, ay in allowed)


def test_threshold_ignores_test_labels(msgs):
    flipped = [
        dataclasses.replace(m, label="legit" if m.label == "scam" else "scam") if m.split == "test" else m for m in msgs
    ]
    kw = {"leakage_check": False, "calibration": "isotonic", "compare_calibration": True}
    a, _ = evaluate_method("tfidf", TfidfLogReg, msgs, **kw)
    b, _ = evaluate_method("tfidf", TfidfLogReg, flipped, **kw)
    assert a["threshold_tuned_on_train"] == b["threshold_tuned_on_train"]
    for kind in ("none", "isotonic", "sigmoid"):
        ca, cb = a["calibration"][kind], b["calibration"][kind]
        assert ca["threshold_tuned_on_train"] == cb["threshold_tuned_on_train"]
        assert ca["fold_thresholds"] == cb["fold_thresholds"]
        assert ca["brier"]["train_oof"] == cb["brier"]["train_oof"]
    assert a["test_at_tuned"]["fn"] != b["test_at_tuned"]["fn"]  # the test labels did change


def test_default_path_is_unchanged_and_none_row_matches_it(msgs):
    plain, _ = evaluate_method("tfidf", TfidfLogReg, msgs, per_language=True)
    both, _ = evaluate_method("tfidf", TfidfLogReg, msgs, per_language=True, compare_calibration=True)
    cal = both.pop("calibration")
    assert both == plain  # the comparison only adds a key
    none = cal["none"]
    assert none["threshold_tuned_on_train"] == plain["threshold_tuned_on_train"]
    assert none["fold_thresholds"] == plain["per_language_threshold"]["fold_thresholds"]["global"]
    assert none["test"] == plain["test_at_tuned"]
    assert "vs_none_paired_bootstrap_95" not in none
    assert set(cal) == {"none", "isotonic", "sigmoid"}


def test_calibrated_path_uses_calibrated_scores(msgs, train_oof):
    train, y_tr, p_oof = train_oof
    res, _ = evaluate_method(
        "tfidf", TfidfLogReg, msgs, leakage_check=False, calibration="sigmoid", compare_calibration=True
    )
    expected = best_threshold(y_tr, cross_fit_calibrated("sigmoid", y_tr, p_oof, grouped_folds(train)), 50, 1)
    assert res["threshold_tuned_on_train"] == expected == res["calibration"]["sigmoid"]["threshold_tuned_on_train"]
    assert res["test_at_tuned"] == res["calibration"]["sigmoid"]["test"]


def test_calibration_needs_a_learned_model(msgs):
    with pytest.raises(ValueError, match="learned"):
        evaluate_method("rules", RuleClassifier, msgs, learned=False, calibration="isotonic")
    with pytest.raises(ValueError, match="calibration must be"):
        evaluate_method("tfidf", TfidfLogReg, msgs, calibration="beta")


def test_cli_evaluate_calibration_flag(tmp_path):
    args = ["evaluate", "--methods", "tfidf,embed", "--fake-embeddings", "--variants", "3"]
    assert main(args + ["--calibration", "isotonic", "--out", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert res["calibration"] == "isotonic"
    for name in ("tfidf", "embed"):
        m = res["methods"][name]
        assert m["threshold_tuned_on_train"] == m["calibration"]["isotonic"]["threshold_tuned_on_train"]
        assert m["test_at_tuned"]["fp"] == m["calibration"]["isotonic"]["test"]["fp"]
    md = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert "## Calibration before the threshold" in md and "isotonic calibration" in md
    with pytest.raises(SystemExit) as exc:
        main(args + ["--calibration", "beta", "--out", str(tmp_path)])
    assert exc.value.code == 2


def test_cli_evaluate_default_has_no_calibration(tmp_path):
    assert main(["evaluate", "--methods", "tfidf", "--variants", "3", "--out", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    m = res["methods"]["tfidf"]
    assert res["calibration"] == "none"
    assert m["threshold_tuned_on_train"] == m["calibration"]["none"]["threshold_tuned_on_train"]


def test_score_bootstrap_shapes(msgs):
    test = split(msgs, "test")
    y = [m.y for m in test]
    out = ev.score_bootstrap(test, [float(v) for v in y], y, reps=50)
    assert out["precision"] == [1.0, 1.0] and out["false_alarm_rate"] == [0.0, 0.0]
    assert out["brier"] == [0.0, 0.0] and out["ece"] == [0.0, 0.0]
