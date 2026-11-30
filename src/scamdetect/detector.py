"""One object that the CLI and the API share: a trained classifier, its threshold, and the explainer."""

from __future__ import annotations

from dataclasses import dataclass

from .evaluate import best_threshold, out_of_fold
from .explain import Explanation, explain, finalize
from .generate import generate, split
from .llm import LLMClassifier, LLMClient, LLMConfig
from .models import EmbeddingLinear, HashingEncoder, MemoEncoder, SentenceTransformerEncoder, TfidfLogReg
from .rules import RuleClassifier

METHODS = ("rules", "tfidf", "embed", "llm")


@dataclass
class Verdict:
    label: str
    p_scam: float
    threshold: float
    method: str
    explanation: Explanation | None = None

    def to_dict(self) -> dict:
        d = {"label": self.label, "p_scam": round(self.p_scam, 4), "threshold": self.threshold, "method": self.method}
        if self.explanation is not None:
            d["explanation"] = self.explanation.to_dict()
        return d


class Detector:
    def __init__(self, model, method: str, threshold: float, llm_client: LLMClient | None = None):
        self.model = model
        self.method = method
        self.threshold = threshold
        self.llm_client = llm_client

    @classmethod
    def build(
        cls,
        method: str = "tfidf",
        *,
        threshold: float | None = None,
        cost_fn: float = 50.0,
        cost_fp: float = 1.0,
        embed_model: str | None = None,
        fake_embeddings: bool = False,
        llm_config: LLMConfig | None = None,
        variants: int = 12,
        seed: int = 0,
    ) -> Detector:
        """Train ``method`` on the synthetic train split.

        Without an explicit ``threshold``, learned models get the cost-tuned
        threshold from out-of-fold train predictions (same rule as the evaluation).
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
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
        if threshold is None:
            if learned:
                p = out_of_fold(factory, train)
            else:
                p = model.predict_proba(texts)
            threshold = best_threshold(y, p, cost_fn, cost_fp)
        return cls(model, method, threshold, llm_client=client)

    def classify(self, text: str, with_explanation: bool = True, llm_explain: bool = False) -> Verdict:
        p = float(self.model.predict_proba([text])[0])
        label = "scam" if p >= self.threshold else "legit"
        exp = None
        if with_explanation:
            exp = explain(text, self.llm_client if llm_explain else None)
            if exp.verdict != label:
                # The classifier decides the label; the explainer only supplies reasons and advice.
                flags = exp.red_flags
                if label == "scam" and not flags:
                    flags = ["Scored as likely scam by the classifier; no single rule explains it."]
                exp = finalize(label, flags, [], exp.source, text)
        return Verdict(label=label, p_scam=p, threshold=self.threshold, method=self.method, explanation=exp)

