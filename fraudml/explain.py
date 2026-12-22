"""Reason codes for alerts, so an analyst sees why a transaction scored high.

Global importance comes from permutation importance on validation data (the drop
in average precision when a feature is shuffled). For one alert, each of the most
important features is reset to its typical legitimate value and the transaction
is re-scored; the features whose reset lowers the score most are the reasons.
This follows what the model actually does rather than a separate rulebook.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

TEXT = {
    "amount_z": "amount far above this customer's usual debits",
    "amount_to_max_ratio": "larger than any earlier debit by this customer",
    "new_counterparty": "first payment to or from this counterparty",
    "new_device": "first use of this device",
    "night": "made between midnight and 6 am",
    "foreign": "made from outside the home country",
    "txn_count_1h": "many transactions in the last hour",
    "txn_count_24h": "many transactions in the last 24 hours",
    "debit_sum_24h": "high total spent in the last 24 hours",
    "small_online_count_1h": "several tiny online payments in the last hour",
    "credit_sum_6h": "large amount received in the last 6 hours",
    "out_to_recent_in_ratio": "passes on a large share of money just received",
    "cash_deposits_near_threshold_7d": "repeated cash deposits just under the reporting threshold this week",
    "cash_deposit_sum_7d": "high cash deposited this week",
    "near_threshold": "cash deposit just under the reporting threshold",
    "log_amount": "unusually large amount",
    "hour": "unusual time of day",
    "is_credit": "incoming money",
    "ch_card_present": "not a card-present payment",
    "ch_online": "online payment",
    "ch_transfer": "bank transfer",
    "ch_atm": "ATM transaction",
    "ch_cash_deposit": "cash deposit",
    "account_age_days": "account age",
}


@dataclass
class ReasonCoder:
    importance: pd.Series  # feature -> permutation importance, descending
    baseline: pd.Series  # median value among legitimate transactions
    candidates: int = 10
    min_drop: float = 0.02

    @classmethod
    def fit(cls, model, X_val: pd.DataFrame, y_val: np.ndarray, X_legit: pd.DataFrame, seed: int = 0) -> ReasonCoder:
        pi = permutation_importance(
            model, X_val, y_val, scoring="average_precision", n_repeats=3, random_state=seed, n_jobs=1
        )
        importance = pd.Series(pi.importances_mean, index=X_val.columns).clip(lower=0).sort_values(ascending=False)
        return cls(importance, X_legit.median())

    def reasons(self, model, X: pd.DataFrame, top: int = 3) -> list[list[str]]:
        """Reasons for each row of X (call it on alerts only; it re-scores each candidate)."""
        if X.empty:
            return []
        base = model.predict_proba(X)[:, 1]
        feats = [f for f in self.importance.index[: self.candidates] if self.importance[f] > 0]
        drops = {}
        for f in feats:
            reset = X.copy()
            reset[f] = self.baseline[f]
            drops[f] = base - model.predict_proba(reset)[:, 1]
        table = pd.DataFrame(drops, index=X.index)
        out = []
        for i in X.index:
            row = table.loc[i].sort_values(ascending=False)
            out.append([TEXT.get(f, f) for f, d in row.items() if d >= self.min_drop][:top])
        return out

    def importance_report(self, top: int = 10) -> list[dict]:
        return [{"feature": f, "importance": round(float(v), 4)} for f, v in self.importance.head(top).items()]
