"""Load a trained bundle and score transactions, with reason codes for alerts."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from fraudml import rules
from fraudml.features import build_features


class Scorer:
    def __init__(self, bundle: dict) -> None:
        self.model = bundle["model"]
        self.threshold = float(bundle["threshold"])
        self.features: list[str] = list(bundle["features"])
        self.coder = bundle["reason_coder"]
        self.meta = bundle.get("meta", {})

    @classmethod
    def load(cls, path: Path) -> Scorer:
        return cls(joblib.load(path))

    def score_features(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [f for f in self.features if f not in X.columns]
        if missing:
            raise ValueError(f"missing features: {', '.join(missing)}")
        out = pd.DataFrame(index=X.index)
        out["score"] = self.model.predict_proba(X[self.features])[:, 1]
        out["alert"] = out["score"] >= self.threshold
        fired = rules.evaluate(X)
        out["rules_fired"] = fired[list(rules.RULES)].apply(lambda r: ",".join(r.index[r]), axis=1)
        out["reasons"] = ""
        alerts = X.loc[out["alert"], self.features]
        if not alerts.empty:
            out.loc[alerts.index, "reasons"] = ["; ".join(r) for r in self.coder.reasons(self.model, alerts)]
        return out

    def score_transactions(self, tx: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
        tx = tx.copy()
        tx["ts"] = pd.to_datetime(tx["ts"])
        tx["device_id"] = tx["device_id"].fillna("")
        scored = self.score_features(build_features(tx, customers))
        return tx[["txn_id", "ts", "customer_id", "amount", "channel"]].join(scored)
