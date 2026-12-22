"""Train and compare: scenario rules vs logistic regression vs gradient boosting.

The split is by time (train Jan-Apr, validation May, test June) because fraud
models are always used on future data; a random split would leak a customer's
own later behaviour into training. The alert threshold is chosen on validation
to minimise review + missed-fraud cost, then frozen and applied to test.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraudml import __version__, metrics, rules
from fraudml.explain import ReasonCoder
from fraudml.features import FEATURES, build_features
from fraudml.monitor import psi_table
from fraudml.simulate import SimConfig, simulate

DAILY_CAPACITY = 20  # alerts one analyst team can work per day


@dataclass
class Split:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    typology: pd.Series
    days: float


@dataclass
class TrainResult:
    report: dict
    model: object
    threshold: float
    reason_coder: ReasonCoder
    test_scores: pd.DataFrame = field(repr=False)


def split_by_time(tx: pd.DataFrame, feats: pd.DataFrame, train_days: int, val_days: int) -> tuple[Split, ...]:
    day = (tx["ts"] - tx["ts"].min().normalize()).dt.days
    edges = [
        ("train", 0, train_days),
        ("validation", train_days, train_days + val_days),
        ("test", train_days + val_days, int(day.max()) + 1),
    ]
    out = []
    for name, lo, hi in edges:
        m = (day >= lo) & (day < hi)
        out.append(Split(name, feats[m], tx.loc[m, "is_fraud"].to_numpy(), tx.loc[m, "typology"], hi - lo))
    return tuple(out)


def models(seed: int) -> dict:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5)
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=300,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.15,
            random_state=seed,
        ),
    }


def evaluate_scores(split: Split, score: np.ndarray, threshold: float) -> dict:
    alert = score >= threshold
    return {
        **metrics.ranking(split.y, score),
        "at_threshold": metrics.at_threshold(split.y, alert, split.days),
        "at_capacity": metrics.at_capacity(split.y, score, int(DAILY_CAPACITY * split.days)),
        "recall_by_typology": metrics.recall_by_typology(split.typology, alert),
    }


def run(cfg: SimConfig, train_days: int = 120, val_days: int = 30) -> TrainResult:
    tx, customers = simulate(cfg)
    feats = build_features(tx, customers)
    train, val, test = split_by_time(tx, feats, train_days, val_days)

    report: dict = {
        "version": __version__,
        "data": {
            "transactions": len(tx),
            "customers": len(customers),
            "fraud_rate": round(float(tx["is_fraud"].mean()), 4),
            **{s.name: {"rows": len(s.y), "frauds": int(s.y.sum())} for s in (train, val, test)},
        },
        "costs": {"review_per_alert": metrics.REVIEW_COST, "missed_case": metrics.MISSED_COST},
        "daily_capacity": DAILY_CAPACITY,
        "models": {},
    }

    # rules baseline: fixed logic, nothing to fit
    rule_test = rules.evaluate(test.X)
    rule_score = rule_test[list(rules.RULES)].sum(axis=1).to_numpy(dtype=float)
    report["models"]["rules"] = evaluate_scores(test, rule_score, 1.0)
    report["models"]["rules"]["per_rule_alerts"] = {r: int(rule_test[r].sum()) for r in rules.RULES}

    fitted, thresholds, test_scores = {}, {}, {}
    for name, model in models(cfg.seed).items():
        model.fit(train.X[FEATURES], train.y)
        t = metrics.best_threshold(val.y, model.predict_proba(val.X[FEATURES])[:, 1])
        s = model.predict_proba(test.X[FEATURES])[:, 1]
        report["models"][name] = {"threshold": round(t, 5), **evaluate_scores(test, s, t)}
        fitted[name], thresholds[name], test_scores[name] = model, t, s

    best = "gradient_boosting"
    coder = ReasonCoder.fit(fitted[best], val.X[FEATURES], val.y, train.X[FEATURES][train.y == 0])
    report["chosen_model"] = best
    report["feature_importance"] = coder.importance_report()
    report["drift_train_vs_test"] = psi_table(train.X[FEATURES], test.X[FEATURES]).head(8).to_dict("records")

    scored = test.X.copy()
    scored["txn_id"] = tx.loc[test.X.index, "txn_id"]
    scored["ts"] = tx.loc[test.X.index, "ts"]
    scored["customer_id"] = tx.loc[test.X.index, "customer_id"]
    scored["amount"] = tx.loc[test.X.index, "amount"]
    scored["channel"] = tx.loc[test.X.index, "channel"]
    scored["typology"] = test.typology
    scored["is_fraud"] = test.y
    scored["rules_fired"] = rule_test[list(rules.RULES)].apply(lambda r: ",".join(r.index[r]), axis=1)
    for name, s in test_scores.items():
        scored[f"score_{name}"] = s
    return TrainResult(report, fitted[best], thresholds[best], coder, scored)


def save(result: TrainResult, artifacts: Path, reports: Path) -> None:
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": result.model,
        "threshold": result.threshold,
        "features": FEATURES,
        "reason_coder": result.reason_coder,
        "meta": {"version": __version__, "sklearn": sklearn.__version__, "python": platform.python_version()},
    }
    joblib.dump(bundle, artifacts / "model.joblib")
    result.test_scores.to_parquet(artifacts / "test_scores.parquet")
    (reports / "metrics.json").write_text(json.dumps(result.report, indent=2, default=str))
