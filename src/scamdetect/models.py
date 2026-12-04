"""Learned classifiers: TF-IDF + logistic regression, and embeddings + a linear head.

All classifiers share one small interface: ``fit(texts, y)`` and
``predict_proba(texts) -> list[float]`` (probability of "scam").
"""

from __future__ import annotations

import hashlib
import os
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


class Classifier(Protocol):
    name: str

    def fit(self, texts: list[str], y: list[int]) -> Classifier: ...

    def predict_proba(self, texts: list[str]) -> list[float]: ...


# scikit-learn's default token pattern (\b\w\w+\b) splits Devanagari words at every
# vowel sign, because the signs are not \w: "नहीं" became "नह". This pattern keeps
# the Devanagari block (U+0900-U+097F) together, minus the danda punctuation marks.
WORD_TOKEN = r"(?u)[\wऀ-ॣ०-ॿ]{2,}"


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
                            (
                                "word",
                                TfidfVectorizer(
                                    analyzer="word",
                                    ngram_range=(1, 2),
                                    min_df=2,
                                    token_pattern=WORD_TOKEN,
                                    sublinear_tf=True,
                                    lowercase=True,
                                ),
                            ),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True
                                ),
                            ),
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


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class SentenceTransformerEncoder:
    """Thin wrapper around sentence-transformers (optional dependency).

    ``model`` may be a hub id or a local directory; ``SCAMDETECT_EMBED_MODEL``
    overrides the default. Threads are capped so it stays polite on a shared CPU.
    """

    def __init__(self, model: str | None = None, threads: int = 4, batch_size: int = 64):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise RuntimeError("install the 'embed' extra: pip install -e '.[embed]'") from exc
        torch.set_num_threads(threads)
        self.model_name = model or os.environ.get("SCAMDETECT_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.model = SentenceTransformer(self.model_name, device="cpu")
        self.batch_size = batch_size

    def encode(self, texts):
        return np.asarray(
            self.model.encode(
                list(texts), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
            )
        )


class HashingEncoder:
    """Deterministic stand-in for tests and CI: hashed character trigrams, L2-normalised.

    It is not a language model and its scores mean nothing; it exists so the
    embedding code path runs with no download.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            t = f"  {text.lower()}  "
            for i in range(len(t) - 2):
                h = int.from_bytes(hashlib.blake2b(t[i : i + 3].encode(), digest_size=4).digest(), "little")
                out[row, h % self.dim] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class MemoEncoder:
    """Cache embeddings by text so cross-validation folds do not re-encode the same messages."""

    def __init__(self, inner: Encoder):
        self.inner = inner
        self.cache: dict[str, np.ndarray] = {}

    def encode(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            for t, v in zip(missing, self.inner.encode(missing), strict=True):
                self.cache[t] = v
        return np.stack([self.cache[t] for t in texts])


class EmbeddingLinear:
    """Frozen multilingual sentence embeddings + logistic regression head."""

    name = "embedding_linear"

    def __init__(self, encoder: Encoder, C: float = 4.0, seed: int = 0):
        self.encoder = encoder
        self.clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed)
        self._cache: dict[str, np.ndarray] = {}

    def _embed(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for t, v in zip(missing, self.encoder.encode(missing), strict=True):
                self._cache[t] = v
        return np.stack([self._cache[t] for t in texts])

    def fit(self, texts, y):
        self.clf.fit(self._embed(list(texts)), list(y))
        return self

    def predict_proba(self, texts):
        return self.clf.predict_proba(self._embed(list(texts)))[:, 1].tolist()
