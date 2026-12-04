import json

import pytest
from fastapi.testclient import TestClient

from scamdetect import api
from scamdetect.cli import main
from scamdetect.detector import Detector

HINGLISH = "Aapka bijli connection aaj raat 9 baje kaat diya jayega. Turant officer ko call karo."
HINDI = "आपका बिजली कनेक्शन आज काटा जाएगा। https://secure-verify-acct.example.net/n पर भुगतान करें"
ENGLISH = "Your parcel is held at customs. Pay the clearance fee today to release it."
SCAM = "Dear customer your PQR Bank account will be blocked today. Update KYC now: http://kyc-update-now.example/ab12"
LEGIT = "Ghar safely pahunch gaya. Dinner ke baad call karta hoon."


@pytest.fixture(scope="module")
def client(monkeypatch_module):
    monkeypatch_module.delenv("SCAMDETECT_METHOD", raising=False)
    monkeypatch_module.delenv("SCAMDETECT_THRESHOLD", raising=False)
    api.get_detector.cache_clear()
    with TestClient(api.app) as c:
        yield c
    api.get_detector.cache_clear()


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_healthz(client):
    assert client.get("/healthz").json()["status"] == "ok"


def test_classify_scam_and_legit(client):
    r = client.post("/classify", json={"text": SCAM}).json()
    assert r["label"] == "scam" and r["method"] == "tfidf"
    assert any("1930" in a for a in r["explanation"]["advice"])
    r2 = client.post("/classify", json={"text": LEGIT, "explain": False}).json()
    assert r2["label"] == "legit" and r2["explanation"] is None


def test_classify_validates_input(client):
    assert client.post("/classify", json={"text": ""}).status_code == 422
    assert client.post("/classify", json={"text": "x" * 2001}).status_code == 422


@pytest.mark.parametrize("method", ["rules", "llm"])
def test_detector_other_methods(method):
    det = Detector.build(method)
    assert det.classify(SCAM).label == "scam"
    assert det.classify(LEGIT).label == "legit"


def test_detector_fake_embeddings_runs():
    det = Detector.build("embed", fake_embeddings=True, variants=3)
    v = det.classify(SCAM)
    assert 0.0 <= v.p_scam <= 1.0 and v.explanation is not None


def test_classifier_label_wins_over_explainer():
    det = Detector.build("rules", threshold=0.0)  # every message is "scam"
    v = det.classify(LEGIT)
    assert v.label == "scam" and v.explanation.verdict == "scam"
    assert v.explanation.red_flags and any("1930" in a for a in v.explanation.advice)


def test_cli_generate_classify_explain(tmp_path, capsys):
    out = tmp_path / "m.jsonl"
    assert main(["generate", "--out", str(out), "--variants", "2"]) == 0
    assert out.exists()
    capsys.readouterr()
    assert main(["classify", SCAM, "--method", "rules"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "scam"
    assert main(["explain", SCAM, "--method", "rules"]) == 0
    text = capsys.readouterr().out
    assert "Verdict: SCAM" in text and "1930" in text and "cybercrime.gov.in" in text


def test_cli_evaluate_small(tmp_path):
    args = ["evaluate", "--methods", "rules,tfidf,embed,llm", "--fake-embeddings", "--variants", "3"]
    assert main(args + ["--out", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert set(res["methods"]) == {"rules", "tfidf", "embed", "llm"}
    assert res["data"]["synthetic"] is True
    assert (tmp_path / "RESULTS.md").read_text(encoding="utf-8").startswith("# Results (synthetic data)")


def test_mock_llm_row_is_labelled_in_every_table(tmp_path):
    args = ["evaluate", "--methods", "rules,llm", "--variants", "2", "--out", str(tmp_path)]
    assert main(args) == 0
    md = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert md.count("(d) LLM classifier") == md.count("(d) LLM classifier [mock]") >= 7


@pytest.fixture(scope="module")
def per_lang_detector():
    return Detector.build("tfidf", threshold_mode="per_language", variants=3)


def test_detector_per_language_routes_by_language(per_lang_detector):
    det = per_lang_detector
    assert set(det.lang_thresholds) == {"en", "hi", "hinglish"}
    for text, lang in ((HINGLISH, "hinglish"), (HINDI, "hi"), (ENGLISH, "en")):
        v = det.classify(text, with_explanation=False)
        assert v.language == lang and v.threshold == det.lang_thresholds[lang]
        assert v.to_dict()["threshold_mode"] == "per_language"


def test_detector_global_mode_is_default():
    det = Detector.build("rules")
    v = det.classify(HINGLISH, with_explanation=False)
    assert v.threshold_mode == "global" and v.threshold == det.threshold and v.language == "hinglish"
    assert det.lang_thresholds is None


def test_detector_rejects_bad_mode_combinations():
    with pytest.raises(ValueError):
        Detector.build("rules", threshold_mode="per_word")
    with pytest.raises(ValueError):
        Detector.build("rules", threshold=0.3, threshold_mode="per_language")


def test_cli_threshold_mode(capsys):
    assert main(["classify", HINGLISH, "--method", "rules", "--threshold-mode", "per_language"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["threshold_mode"] == "per_language" and out["language"] == "hinglish"
    assert main(["explain", HINGLISH, "--method", "rules", "--threshold-mode", "per_language"]) == 0
    assert "for language 'hinglish'" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(["classify", HINGLISH, "--threshold", "0.3", "--threshold-mode", "per_language"])
    assert exc.value.code == 2


def test_api_threshold_mode_from_env(monkeypatch):
    monkeypatch.setenv("SCAMDETECT_METHOD", "rules")
    monkeypatch.setenv("SCAMDETECT_THRESHOLD_MODE", "per_language")
    monkeypatch.delenv("SCAMDETECT_THRESHOLD", raising=False)
    api.get_detector.cache_clear()
    try:
        with TestClient(api.app) as c:
            r = c.post("/classify", json={"text": HINDI, "explain": False}).json()
        assert r["threshold_mode"] == "per_language" and r["language"] == "hi"
        assert r["threshold"] == api.get_detector().lang_thresholds["hi"]
    finally:
        api.get_detector.cache_clear()


@pytest.mark.parametrize(
    "env, needle",
    [
        ({"SCAMDETECT_THRESHOLD": "0.3", "SCAMDETECT_THRESHOLD_MODE": "per_language"}, "cannot be combined"),
        ({"SCAMDETECT_THRESHOLD": "high"}, "is not a number"),
        ({"SCAMDETECT_THRESHOLD": "1.5"}, "between 0 and 1"),
        ({"SCAMDETECT_THRESHOLD": "nan"}, "between 0 and 1"),
        ({"SCAMDETECT_THRESHOLD_MODE": "per_word"}, "SCAMDETECT_THRESHOLD_MODE"),
        ({"SCAMDETECT_METHOD": "bert"}, "SCAMDETECT_METHOD"),
        ({"SCAMDETECT_CALIBRATION": "beta"}, "SCAMDETECT_CALIBRATION"),
        ({"SCAMDETECT_METHOD": "rules", "SCAMDETECT_CALIBRATION": "isotonic"}, "needs a learned method"),
    ],
)
def test_api_settings_reject_bad_env(env, needle):
    with pytest.raises(api.ConfigError, match=needle):
        api.settings_from_env(env)


def test_api_settings_defaults_and_valid_values():
    defaults = {"method": "tfidf", "threshold": None, "threshold_mode": "global", "calibration": "none"}
    assert api.settings_from_env({}) == defaults
    s = api.settings_from_env({"SCAMDETECT_METHOD": "rules", "SCAMDETECT_THRESHOLD": " 0.4 "})
    assert s == defaults | {"method": "rules", "threshold": 0.4}
    assert api.settings_from_env({"SCAMDETECT_CALIBRATION": "isotonic"})["calibration"] == "isotonic"


def test_api_conflicting_env_fails_at_startup_and_never_500s(monkeypatch):
    monkeypatch.setenv("SCAMDETECT_THRESHOLD", "0.3")
    monkeypatch.setenv("SCAMDETECT_THRESHOLD_MODE", "per_language")
    api.get_detector.cache_clear()
    try:
        # with the lifespan hook (how uvicorn runs it): start-up stops with the message
        with pytest.raises(api.ConfigError, match="cannot be combined"):
            with TestClient(api.app):
                pass
        # without it: the request gets a 503 that says what is wrong, not a bare 500
        r = TestClient(api.app).post("/classify", json={"text": SCAM})
        assert r.status_code == 503
        assert "SCAMDETECT_THRESHOLD" in r.json()["detail"]
    finally:
        api.get_detector.cache_clear()


@pytest.fixture(scope="module")
def calibrated_detector():
    return Detector.build("tfidf", calibration="isotonic", variants=3)


def test_detector_calibration_matches_the_evaluation(calibrated_detector):
    from scamdetect.evaluate import Calibrator, best_threshold, cross_fit_calibrated, grouped_folds, out_of_fold
    from scamdetect.generate import generate, split
    from scamdetect.models import TfidfLogReg

    det = calibrated_detector
    train = split(generate(variants_per_template=3), "train")
    y = [m.y for m in train]
    raw = out_of_fold(TfidfLogReg, train)
    calibrated = cross_fit_calibrated("isotonic", y, raw, grouped_folds(train))
    assert det.threshold == best_threshold(y, calibrated, 50, 1)
    v = det.classify(SCAM, with_explanation=False)
    raw_p = det.model.predict_proba([SCAM])
    assert v.p_scam == pytest.approx(float(Calibrator("isotonic").fit(raw, y).transform(raw_p)[0]))
    assert v.calibration == "isotonic" and v.to_dict()["calibration"] == "isotonic"


def test_detector_default_is_uncalibrated():
    det = Detector.build("rules")
    v = det.classify(SCAM, with_explanation=False)
    assert v.calibration == "none" and v.p_scam == pytest.approx(det.model.predict_proba([SCAM])[0])


def test_detector_rejects_calibration_for_untrained_methods():
    with pytest.raises(ValueError, match="learned"):
        Detector.build("rules", calibration="isotonic")
    with pytest.raises(ValueError, match="calibration must be"):
        Detector.build("tfidf", calibration="beta")


def test_cli_classify_calibration_flag(capsys):
    assert main(["classify", SCAM, "--calibration", "sigmoid"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["calibration"] == "sigmoid" and out["label"] == "scam"
    with pytest.raises(SystemExit) as exc:
        main(["classify", SCAM, "--method", "rules", "--calibration", "isotonic"])
    assert exc.value.code == 2


def test_api_calibration_from_env(monkeypatch):
    monkeypatch.setenv("SCAMDETECT_METHOD", "tfidf")
    monkeypatch.setenv("SCAMDETECT_CALIBRATION", "isotonic")
    monkeypatch.delenv("SCAMDETECT_THRESHOLD", raising=False)
    monkeypatch.delenv("SCAMDETECT_THRESHOLD_MODE", raising=False)
    api.get_detector.cache_clear()
    try:
        with TestClient(api.app) as c:
            r = c.post("/classify", json={"text": SCAM, "explain": False}).json()
        assert r["calibration"] == "isotonic" and r["label"] == "scam"
    finally:
        api.get_detector.cache_clear()
