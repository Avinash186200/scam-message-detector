"""Small FastAPI service.

Environment: ``SCAMDETECT_METHOD`` (default ``tfidf``), ``SCAMDETECT_THRESHOLD``
(default: cost-tuned on the train split), ``SCAMDETECT_THRESHOLD_MODE``
(``global``, the default, or ``per_language``), ``SCAMDETECT_CALIBRATION``
(``none``, the default, ``isotonic`` or ``sigmoid``; ``tfidf`` and ``embed``
only), plus the ``SCAMDETECT_LLM_*``
variables read by the LLM adapter. The model is trained on first use from the
synthetic generator, which takes a few seconds for TF-IDF.

The variables are checked when the app starts, so a bad value or a conflicting
pair (an explicit threshold with ``per_language`` mode, or calibration with
a method that is not trained) stops start-up with a
message that names the variable. If the app is served without its lifespan
hook, the same check runs on the first request and answers 503 with that
message instead of a bare 500.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .detector import LEARNED_METHODS, METHODS, THRESHOLD_MODES, Detector
from .evaluate import CALIBRATIONS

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
    calibration: str
    explanation: ExplanationOut | None = None


class ConfigError(ValueError):
    """A ``SCAMDETECT_*`` setting is invalid or conflicts with another one."""


def settings_from_env(env: Mapping[str, str] | None = None) -> dict:
    """Read and check the ``SCAMDETECT_*`` settings; return keyword arguments for ``Detector.build``."""
    env = os.environ if env is None else env
    method = env.get("SCAMDETECT_METHOD") or "tfidf"
    if method not in METHODS:
        raise ConfigError(f"SCAMDETECT_METHOD={method!r} is not one of {', '.join(METHODS)}")
    mode = env.get("SCAMDETECT_THRESHOLD_MODE") or "global"
    if mode not in THRESHOLD_MODES:
        raise ConfigError(f"SCAMDETECT_THRESHOLD_MODE={mode!r} is not one of {', '.join(THRESHOLD_MODES)}")
    raw = (env.get("SCAMDETECT_THRESHOLD") or "").strip()
    threshold = None
    if raw:
        try:
            threshold = float(raw)
        except ValueError:
            raise ConfigError(f"SCAMDETECT_THRESHOLD={raw!r} is not a number") from None
        if math.isnan(threshold) or not 0.0 <= threshold <= 1.0:
            raise ConfigError(f"SCAMDETECT_THRESHOLD={raw!r} must be between 0 and 1")
        if mode == "per_language":
            raise ConfigError(
                "SCAMDETECT_THRESHOLD sets one global threshold, so it cannot be combined with "
                "SCAMDETECT_THRESHOLD_MODE=per_language; unset one of them"
            )
    calibration = env.get("SCAMDETECT_CALIBRATION") or "none"
    if calibration not in CALIBRATIONS:
        raise ConfigError(f"SCAMDETECT_CALIBRATION={calibration!r} is not one of {', '.join(CALIBRATIONS)}")
    if calibration != "none" and method not in LEARNED_METHODS:
        raise ConfigError(
            f"SCAMDETECT_CALIBRATION={calibration!r} needs a learned method "
            f"({', '.join(LEARNED_METHODS)}), but SCAMDETECT_METHOD={method!r}"
        )
    return {"method": method, "threshold": threshold, "threshold_mode": mode, "calibration": calibration}


@lru_cache(maxsize=1)
def get_detector() -> Detector:
    s = settings_from_env()
    return Detector.build(s.pop("method"), **s)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings_from_env()  # fail at start-up, not on the first request
    yield


app = FastAPI(
    title="scam-message-detector",
    version=__version__,
    description="Trained on synthetic data only. Not a substitute for official fraud reporting (1930).",
    lifespan=lifespan,
)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> dict:
    try:
        det = get_detector()
    except ConfigError as exc:
        raise HTTPException(status_code=503, detail=f"service misconfigured: {exc}") from None
    return det.classify(req.text, with_explanation=req.explain, llm_explain=req.llm_explain).to_dict()
