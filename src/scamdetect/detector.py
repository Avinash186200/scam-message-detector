"""One object that the CLI and the API share: a trained classifier, its threshold, and the explainer."""

from __future__ import annotations

from dataclasses import dataclass

from .evaluate import (
    CALIBRATIONS,
    Calibrator,
    best_threshold,
    best_thresholds_by_language,
    cross_fit_calibrated,
    grouped_folds,
    out_of_fold,
)
from .explain import Explanation, explain, finalize
from .generate import generate, split
from .lang import detect_language
from .llm import LLMClassifier, LLMClient, LLMConfig
from .models import EmbeddingLinear, HashingEncoder, MemoEncoder, SentenceTransformerEncoder, TfidfLogReg
from .rules import RuleClassifier

METHODS = ("rules", "tfidf", "embed", "llm")
LEARNED_METHODS = ("tfidf", "embed")  # trained, so they have out-of-fold scores to calibrate on
THRESHOLD_MODES = ("global", "per_language")


@dataclass
class Verdict:
    label: str
    p_scam: float
    threshold: float
    method: str
    explanation: Explanation | None = None
    language: str = ""
    threshold_mode: str = "global"
    calibration: str = "none"

    def to_dict(self) -> dict:
        d = {
            "label": self.label,
            "p_scam": round(self.p_scam, 4),
            "threshold": self.threshold,
            "method": self.method,
            "language": self.language,
            "threshold_mode": self.threshold_mode,
            "calibration": self.calibration,
        }
        if self.explanation is not None:
            d["explanation"] = self.explanation.to_dict()
        return d


class Detector:
    def __init__(
        self,
        model,
        method: str,
        threshold: float,
        llm_client: LLMClient | None = None,
        *,
        threshold_mode: str = "global",
        lang_thresholds: dict[str, float] | None = None,
        calibrator: Calibrator | None = None,
    ):
        if threshold_mode not in THRESHOLD_MODES:
            raise ValueError(f"threshold_mode must be one of {THRESHOLD_MODES}")
        if threshold_mode == "per_language" and not lang_thresholds:
            raise ValueError("threshold_mode 'per_language' needs lang_thresholds")
        self.model = model
        self.method = method
        self.threshold = threshold
        self.llm_client = llm_client
        self.threshold_mode = threshold_mode
        self.lang_thresholds = lang_thresholds
        self.calibrator = calibrator or Calibrator("none")

    def threshold_for(self, language: str) -> float:
        if self.threshold_mode == "per_language":
            return self.lang_thresholds.get(language, self.threshold)
        return self.threshold

    @classmethod
    def build(
        cls,
        method: str = "tfidf",
        *,
        threshold: float | None = None,
        threshold_mode: str = "global",
        cost_fn: float = 50.0,
        cost_fp: float = 1.0,
        embed_model: str | None = None,
        fake_embeddings: bool = False,
        llm_config: LLMConfig | None = None,
        calibration: str = "none",
        variants: int = 12,
        seed: int = 0,
    ) -> Detector:
        """Train ``method`` on the synthetic train split.

        Without an explicit ``threshold``, learned models get the cost-tuned
        threshold from out-of-fold train predictions (same rule as the evaluation).
        ``threshold_mode="per_language"`` also tunes one threshold per language
        on the same scores; each message then uses the threshold of the language
        ``detect_language`` assigns it. An explicit ``threshold`` is one global
        value, so it cannot be combined with ``per_language``.

        ``calibration`` (``isotonic`` or ``sigmoid``, learned models only) fits
        a calibrator on the out-of-fold train scores, as the evaluation does;
        thresholds are then tuned on cross-fitted calibrated scores, and every
        score the detector returns is calibrated. An explicit ``threshold``
        applies to the calibrated score.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if threshold_mode not in THRESHOLD_MODES:
            raise ValueError(f"threshold_mode must be one of {THRESHOLD_MODES}")
        if threshold is not None and threshold_mode == "per_language":
            raise ValueError("an explicit threshold is global; drop it to use threshold_mode 'per_language'")
        if calibration not in CALIBRATIONS:
            raise ValueError(f"calibration must be one of {CALIBRATIONS}")
        if calibration != "none" and method not in LEARNED_METHODS:
            raise ValueError(f"calibration applies to the learned methods ({', '.join(LEARNED_METHODS)}) only")
        cfg = llm_config or LLMConfig.from_env()
        client = LLMClient(cfg)
        train = split(generate(variants_per_template=variants, seed=seed), "train")
        texts, y = [m.text for m in train], [m.y for m in train]

        if method == "rules":
            factory, learned = RuleClassifier, False
        elif method == "tfidf":
            factory, learned = TfidfLogReg, True
        elif method == "embed":
            encoder = MemoEncoder(HashingEncoder() if fake_embeddings else SentenceTransformerEncoder(embed_model))

            def factory():
                return EmbeddingLinear(encoder)

            learned = True
        else:
            clf = LLMClassifier(client)

            def factory():
                return clf

            learned = False

        model = factory().fit(texts, y)
        lang_thresholds = None
        calibrator = Calibrator(calibration)
        p = None
        if calibration != "none":
            p_raw = out_of_fold(factory, train)
            calibrator.fit(p_raw, y)
            if threshold is None:
                # Cross-fitted scores are only needed to choose the threshold.
                p = cross_fit_calibrated(calibration, y, p_raw, grouped_folds(train)).tolist()
        if threshold is None:
            if p is None:
                p = out_of_fold(factory, train) if learned else model.predict_proba(texts)
            threshold = best_threshold(y, p, cost_fn, cost_fp)
            if threshold_mode == "per_language":
                langs = [detect_language(t) for t in texts]
                lang_thresholds = best_thresholds_by_language(y, p, langs, cost_fn, cost_fp, threshold)
        return cls(
            model,
            method,
            threshold,
            llm_client=client,
            threshold_mode=threshold_mode,
            lang_thresholds=lang_thresholds,
            calibrator=calibrator,
        )

    def classify(self, text: str, with_explanation: bool = True, llm_explain: bool = False) -> Verdict:
        p = float(self.calibrator.transform(self.model.predict_proba([text]))[0])
        language = detect_language(text)
        threshold = self.threshold_for(language)
        label = "scam" if p >= threshold else "legit"
        exp = None
        if with_explanation:
            exp = explain(text, self.llm_client if llm_explain else None)
            if exp.verdict != label:
                # The classifier decides the label; the explainer only supplies reasons and advice.
                flags = exp.red_flags
                if label == "scam" and not flags:
                    flags = ["Scored as likely scam by the classifier; no single rule explains it."]
                exp = finalize(label, flags, [], exp.source, text)
        return Verdict(
            label=label,
            p_scam=p,
            threshold=threshold,
            method=self.method,
            explanation=exp,
            language=language,
            threshold_mode=self.threshold_mode,
            calibration=self.calibrator.kind,
        )
