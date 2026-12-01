"""Small FastAPI service.

Environment: ``SCAMDETECT_METHOD`` (default ``tfidf``), ``SCAMDETECT_THRESHOLD``
(default: cost-tuned on the train split), ``SCAMDETECT_THRESHOLD_MODE``
(``global``, the default, or ``per_language``), plus the ``SCAMDETECT_LLM_*``
variables read by the LLM adapter. The model is trained on first use from the
synthetic generator, which takes a few seconds for TF-IDF.
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import __version__
from .detector import Detector

MAX_CHARS = 2000


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    explain: bool = True
    llm_explain: bool = False


class ExplanationOut(BaseModel):
    verdict: str
    red_flags: list[str]
    advice: list[str]
    source: str


class ClassifyResponse(BaseModel):
    label: str
    p_scam: float
    threshold: float
    method: str
    language: str
    threshold_mode: str
    explanation: ExplanationOut | None = None


@lru_cache(maxsize=1)
def get_detector() -> Detector:
    method = os.environ.get("SCAMDETECT_METHOD", "tfidf")
    thr = os.environ.get("SCAMDETECT_THRESHOLD")
    mode = os.environ.get("SCAMDETECT_THRESHOLD_MODE") or "global"
    return Detector.build(method, threshold=float(thr) if thr else None, threshold_mode=mode)


app = FastAPI(
    title="scam-message-detector",
    version=__version__,
    description="Trained on synthetic data only. Not a substitute for official fraud reporting (1930).",
)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> dict:
    det = get_detector()
    return det.classify(req.text, with_explanation=req.explain, llm_explain=req.llm_explain).to_dict()
