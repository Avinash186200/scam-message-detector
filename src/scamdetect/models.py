"""Learned classifiers: TF-IDF + logistic regression.

All classifiers share one small interface: ``fit(texts, y)`` and
``predict_proba(texts) -> list[float]`` (probability of "scam").
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


class Classifier(Protocol):
    name: str

    def fit(self, texts: list[str], y: list[int]) -> Classifier: ...

    def predict_proba(self, texts: list[str]) -> list[float]: ...


class TfidfLogReg:
    """Word 1-2 grams plus character 2-5 grams (within word boundaries).

    Character n-grams matter here: Hinglish has no fixed spelling ("bhejo",
    "bhejiye", "bhej do") and Devanagari words carry many inflections, so
    sub-word pieces generalise better than whole words.
    """

    name = "tfidf_logreg"

    def __init__(self, C: float = 4.0, seed: int = 0):
        self.pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                                     sublinear_tf=True, lowercase=True)),
                            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                                     sublinear_tf=True, lowercase=True)),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed)),
            ]
        )

    def fit(self, texts, y):
        self.pipeline.fit(list(texts), list(y))
        return self

    def predict_proba(self, texts):
        return self.pipeline.predict_proba(list(texts))[:, 1].tolist()

    def top_features(self, k: int = 15) -> dict[str, list[tuple[str, float]]]:
        names = self.pipeline.named_steps["features"].get_feature_names_out()
        coef = self.pipeline.named_steps["clf"].coef_[0]
        order = np.argsort(coef)
        return {
            "scam": [(str(names[i]), float(coef[i])) for i in order[::-1][:k]],
            "legit": [(str(names[i]), float(coef[i])) for i in order[:k]],
        }
