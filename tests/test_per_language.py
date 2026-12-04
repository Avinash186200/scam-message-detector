import numpy as np
import pytest

from scamdetect.evaluate import (
    best_threshold,
    best_thresholds_by_language,
    evaluate_method,
    full_report,
    out_of_fold,
    paired_template_bootstrap,
    template_bootstrap,
)
from scamdetect.generate import generate, split
from scamdetect.lang import detect_language
from scamdetect.models import TfidfLogReg

HINGLISH = "Aapka bijli connection aaj raat 9 baje kaat diya jayega. Turant officer ko call karo."
HINDI = "आपका बिजली कनेक्शन आज काटा जाएगा। https://secure-verify-acct.example.net/n पर भुगतान करें"
ENGLISH = "Your parcel is held at customs. Pay the clearance fee today to release it."


@pytest.mark.parametrize(
    "text, lang",
    [
        (HINGLISH, "hinglish"),
        (HINDI, "hi"),  # the Latin link must not outvote the Devanagari text
        (ENGLISH, "en"),
        ("Ghar pahunch gaya", "hinglish"),  # one Hindi word is enough in a short message
        ("Reached home safely.", "en"),
        ("", "en"),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_detect_language_matches_generator_labels():
    msgs = generate(variants_per_template=2)
    agree = np.mean([detect_language(m.text) == m.lang for m in msgs])
    assert agree >= 0.99


def test_best_thresholds_by_language_tunes_each_language_alone():
    # en scams score low, so en needs a low threshold; hi scores separate at a high one.
    y = [1, 0, 1, 0, 1, 0]
    p = [0.30, 0.05, 0.90, 0.70, 0.30, 0.05]
    langs = ["en", "en", "hi", "hi", "en", "en"]
    out = best_thresholds_by_language(y, p, langs, cost_fn=50, cost_fp=1, fallback=0.5)
    assert out["en"] <= 0.30 and 0.70 < out["hi"] <= 0.90
    assert out["hinglish"] == 0.5  # no rows: fallback
    assert out["en"] == best_threshold([1, 0, 1, 0], [0.30, 0.05, 0.30, 0.05], 50, 1)


def test_full_report_per_message_threshold_equals_scalar():
    msgs = split(generate(variants_per_template=2), "test")
    p = np.random.default_rng(0).random(len(msgs)).tolist()
    assert full_report(msgs, p, [0.4] * len(msgs), 50, 1) == full_report(msgs, p, 0.4, 50, 1)


def test_paired_bootstrap():
    msgs = split(generate(variants_per_template=2), "test")
    y = [m.y for m in msgs]
    flag_all = [1] * len(msgs)
    same = paired_template_bootstrap(msgs, flag_all, flag_all, 50, 1)
    assert same["macro_f1_change"] == [0.0, 0.0] and same["cost_per_1000_change"] == [0.0, 0.0]
    assert same["share_b_cheaper"] == same["share_b_dearer"] == 0.0
    perfect = paired_template_bootstrap(msgs, flag_all, y, 50, 1)
    assert perfect["cost_per_1000_change"][1] < 0 and perfect["share_b_cheaper"] == 1.0
    # sanity check on the unpaired helper: perfect predictions cost nothing in every resample
    assert template_bootstrap(msgs, y, 50, 1)["cost_per_1000"] == [0.0, 0.0]


def test_evaluate_method_per_language_uses_train_only():
    msgs = generate(variants_per_template=3)
    res, _ = evaluate_method("tfidf", TfidfLogReg, msgs, per_language=True, leakage_check=False)
    pl = res["per_language_threshold"]
    assert set(pl) == {
        "thresholds_tuned_on_train",
        "language_detection_accuracy",
        "test",
        "vs_global_paired_bootstrap_95",
        "fold_thresholds",
    }
    # the thresholds are exactly what the train out-of-fold scores give; test plays no part
    train = split(msgs, "train")
    oof = out_of_fold(TfidfLogReg, train)
    expected = best_thresholds_by_language(
        [m.y for m in train], oof, [detect_language(m.text) for m in train], 50, 1, res["threshold_tuned_on_train"]
    )
    assert pl["thresholds_tuned_on_train"] == expected
    assert all(len(v) == 5 for v in pl["fold_thresholds"].values())
    assert pl["test"]["n"] == res["test_at_tuned"]["n"]
    # without the flag the result has no new key, so global results are untouched
    plain, _ = evaluate_method("tfidf", TfidfLogReg, msgs, leakage_check=False)
    assert "per_language_threshold" not in plain
    assert plain["test_at_tuned"] == res["test_at_tuned"]
