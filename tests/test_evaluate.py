import pytest

from scamdetect.evaluate import best_threshold, binary_report, cost, evaluate_method, random_split
from scamdetect.generate import generate
from scamdetect.models import TfidfLogReg
from scamdetect.rules import RuleClassifier


def test_binary_report_by_hand():
    y = [1, 1, 1, 0, 0, 0, 0]
    p = [1, 1, 0, 1, 0, 0, 0]
    r = binary_report(y, p)
    assert r["confusion"]["matrix"] == [[3, 1], [1, 2]]
    assert r["scam"]["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["scam"]["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["legit"]["precision"] == pytest.approx(3 / 4, abs=1e-4)
    assert r["legit"]["recall"] == pytest.approx(3 / 4, abs=1e-4)
    assert r["fn"] == 1 and r["fp"] == 1


def test_cost_is_asymmetric():
    assert cost(fn=2, fp=10, n=1000, cost_fn=50, cost_fp=1) == {"total": 110, "per_1000_messages": 110.0}


def test_best_threshold_moves_down_when_misses_are_expensive():
    y = [1, 1, 0, 0, 0, 0]
    p = [0.9, 0.3, 0.35, 0.1, 0.1, 0.1]
    assert best_threshold(y, p, cost_fn=1, cost_fp=1) > 0.35
    assert best_threshold(y, p, cost_fn=50, cost_fp=1) <= 0.3


def test_random_split_sizes():
    msgs = generate(variants_per_template=2)
    a, b = random_split(msgs, 0.25)
    assert len(a) + len(b) == len(msgs) and abs(len(b) - len(msgs) / 4) <= 1


def test_evaluate_method_structure():
    msgs = generate(variants_per_template=3)
    res, _ = evaluate_method("tfidf", TfidfLogReg, msgs)
    for key in ("test_at_0.5", "test_at_tuned", "random_split_at_0.5", "train_fit_macro_f1"):
        assert key in res
    t = res["test_at_tuned"]
    assert set(t["by_language"]) == {"en", "hi", "hinglish"}
    assert sum(sum(row) for row in t["confusion"]["matrix"]) == t["n"]
    rules, _ = evaluate_method("rules", RuleClassifier, msgs, learned=False)
    assert "random_split_at_0.5" not in rules
