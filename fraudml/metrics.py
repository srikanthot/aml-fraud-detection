"""Metrics that matter for an alert queue: ranking quality, cost at a threshold,
and how much fraud an investigations team of a given size would catch."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REVIEW_COST = 15.0  # analyst time per alert
MISSED_COST = 400.0  # average loss / regulatory exposure per missed case


def cost(y: np.ndarray, alert: np.ndarray) -> float:
    fp_and_tp = alert.sum()
    fn = ((y == 1) & ~alert).sum()
    return float(REVIEW_COST * fp_and_tp + MISSED_COST * fn)


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold that minimises review + missed cost (chosen on validation data).

    Every distinct score is a candidate: sort descending, and alerting the top k
    costs REVIEW_COST * k + MISSED_COST * (frauds not in the top k)."""
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order]
    k = np.arange(1, len(s) + 1)
    total = REVIEW_COST * k + MISSED_COST * (yy.sum() - np.cumsum(yy))
    boundary = np.append(s[:-1] > s[1:], True)  # only cut between different scores
    total = np.where(boundary, total, np.inf)
    best_k = int(np.argmin(total))
    if MISSED_COST * yy.sum() <= total[best_k]:  # alerting nothing is cheapest
        return float(s[0]) + 1e-9
    return float(s[best_k])


def at_threshold(y: np.ndarray, alert: np.ndarray, days: float) -> dict:
    tp = int(((y == 1) & alert).sum())
    n_alerts = int(alert.sum())
    positives = int(y.sum())
    return {
        "alerts": n_alerts,
        "alerts_per_day": round(n_alerts / days, 1),
        "precision": round(tp / n_alerts, 3) if n_alerts else 0.0,
        "recall": round(tp / positives, 3) if positives else 0.0,
        "cost": round(cost(y, alert)),
    }


def at_capacity(y: np.ndarray, score: np.ndarray, k: int) -> dict:
    """Precision and recall if analysts can only review the top-k scored transactions."""
    k = min(k, len(score))
    top = np.argsort(-score, kind="stable")[:k]
    tp = int(y[top].sum())
    return {"k": k, "precision": round(tp / k, 3), "recall": round(tp / max(int(y.sum()), 1), 3)}


def ranking(y: np.ndarray, score: np.ndarray) -> dict:
    return {
        "pr_auc": round(float(average_precision_score(y, score)), 3),
        "roc_auc": round(float(roc_auc_score(y, score)), 3),
    }


def recall_by_typology(typology: pd.Series, alert: np.ndarray) -> dict:
    frauds = typology[typology.ne("")]
    caught = pd.Series(alert, index=typology.index)[frauds.index]
    return {t: round(float(caught[frauds.eq(t)].mean()), 3) for t in sorted(frauds.unique())}
