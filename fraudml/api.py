"""Scoring API. Takes feature rows (as produced by ``fraudml.features``) and returns
the risk score, the alert decision and reason codes.

    MODEL_PATH=artifacts/model.joblib uvicorn fraudml.api:app
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fraudml import __version__
from fraudml.features import FEATURES
from fraudml.scoring import Scorer

app = FastAPI(title="fraudml scoring", version=__version__)


class ScoreRequest(BaseModel):
    rows: list[dict[str, float]] = Field(min_length=1, max_length=1000)


class ScoredRow(BaseModel):
    score: float
    alert: bool
    rules_fired: list[str]
    reasons: list[str]


@lru_cache
def scorer() -> Scorer:
    path = Path(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
    if not path.exists():
        raise FileNotFoundError(f"no model at {path}; run `python -m fraudml train` first")
    return Scorer.load(path)


@app.get("/health")
def health() -> dict:
    try:
        s = scorer()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"status": "ok", "version": __version__, "threshold": s.threshold, "features": len(s.features), **s.meta}


@app.post("/score", response_model=list[ScoredRow])
def score(req: ScoreRequest) -> list[ScoredRow]:
    missing = sorted(set(FEATURES) - set(req.rows[0]))
    if missing:
        raise HTTPException(422, f"missing features: {', '.join(missing)}")
    try:
        out = scorer().score_features(pd.DataFrame(req.rows))
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except (KeyError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return [
        ScoredRow(
            score=round(float(r.score), 5),
            alert=bool(r.alert),
            rules_fired=[x for x in r.rules_fired.split(",") if x],
            reasons=[x for x in r.reasons.split("; ") if x],
        )
        for r in out.itertuples()
    ]
