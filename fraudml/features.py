"""Point-in-time features: every value for a transaction uses only that customer's
earlier transactions (windows are left-closed), so training never sees the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudml.simulate import REPORTING_THRESHOLD

FEATURES = [
    "log_amount",
    "amount_z",
    "amount_to_max_ratio",
    "is_credit",
    "ch_card_present",
    "ch_online",
    "ch_transfer",
    "ch_atm",
    "ch_cash_deposit",
    "hour",
    "night",
    "foreign",
    "new_counterparty",
    "new_device",
    "account_age_days",
    "txn_count_1h",
    "txn_count_24h",
    "debit_sum_24h",
    "small_online_count_1h",
    "credit_sum_6h",
    "out_to_recent_in_ratio",
    "cash_deposits_near_threshold_7d",
    "cash_deposit_sum_7d",
    "near_threshold",
]


def _rolling(df: pd.DataFrame, column: str, window: str, how: str) -> pd.Series:
    """Per-customer time-window aggregate over earlier rows only."""
    rolled = (
        df.set_index("ts")
        .groupby("customer_id", sort=False)[column]
        .rolling(window, closed="left")
        .agg(how)
        .reset_index(level=0, drop=True)
    )
    return pd.Series(rolled.to_numpy(), index=df.index).fillna(0.0)


def build_features(tx: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """Return one row of features per transaction, aligned to ``tx.index``."""
    df = tx.sort_values(["customer_id", "ts"], kind="stable").copy()
    is_debit = df["direction"].eq("debit")
    f = pd.DataFrame(index=df.index)

    f["log_amount"] = np.log1p(df["amount"])
    # how unusual is this debit for the customer, against their earlier debits
    debit_amt = df["amount"].where(is_debit)
    g = debit_amt.groupby(df["customer_id"])
    past_mean = g.transform(lambda s: s.expanding().mean().shift())
    past_std = g.transform(lambda s: s.expanding().std().shift())
    past_max = g.transform(lambda s: s.expanding().max().shift())
    f["amount_z"] = ((df["amount"] - past_mean) / (past_std.fillna(0) + 1.0)).where(is_debit, 0).fillna(0).clip(-5, 50)
    f["amount_to_max_ratio"] = (df["amount"] / past_max).where(is_debit, 0).fillna(1.0).clip(0, 50)

    f["is_credit"] = (~is_debit).astype(int)
    for ch in ("card_present", "online", "transfer", "atm", "cash_deposit"):
        f[f"ch_{ch}"] = df["channel"].eq(ch).astype(int)
    f["hour"] = df["ts"].dt.hour
    f["night"] = f["hour"].between(0, 5).astype(int)
    f["foreign"] = df["country"].ne("US").astype(int)

    # first time this customer deals with the counterparty or uses the device
    f["new_counterparty"] = (~df.duplicated(["customer_id", "counterparty"])).astype(int)
    has_device = df["device_id"].ne("")
    f["new_device"] = (has_device & ~df.duplicated(["customer_id", "device_id"])).astype(int)

    opened = customers.set_index("customer_id")["open_days_before_start"]
    start = tx["ts"].min().normalize()
    f["account_age_days"] = (df["ts"] - start).dt.days + df["customer_id"].map(opened).to_numpy()

    work = df[["customer_id", "ts"]].copy()
    work["one"] = 1.0
    work["debit"] = df["amount"].where(is_debit, 0.0)
    work["credit"] = df["amount"].where(~is_debit, 0.0)
    work["small_online"] = (df["channel"].eq("online") & (df["amount"] < 10)).astype(float)
    cash = df["channel"].eq("cash_deposit")
    near = cash & df["amount"].between(0.85 * REPORTING_THRESHOLD, REPORTING_THRESHOLD, inclusive="left")
    work["cash"] = df["amount"].where(cash, 0.0)
    work["near"] = near.astype(float)

    f["txn_count_1h"] = _rolling(work, "one", "1h", "sum")
    f["txn_count_24h"] = _rolling(work, "one", "24h", "sum")
    f["debit_sum_24h"] = _rolling(work, "debit", "24h", "sum")
    f["small_online_count_1h"] = _rolling(work, "small_online", "1h", "sum")
    f["credit_sum_6h"] = _rolling(work, "credit", "6h", "sum")
    f["out_to_recent_in_ratio"] = (df["amount"] / f["credit_sum_6h"].replace(0, np.nan)).where(is_debit).fillna(0)
    f["out_to_recent_in_ratio"] = f["out_to_recent_in_ratio"].clip(0, 10)
    f["cash_deposits_near_threshold_7d"] = _rolling(work, "near", "7D", "sum")
    f["cash_deposit_sum_7d"] = _rolling(work, "cash", "7D", "sum")
    f["near_threshold"] = near.astype(int)

    return f.loc[tx.index, FEATURES]
