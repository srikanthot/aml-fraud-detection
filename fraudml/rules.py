"""Scenario rules of the kind a bank's transaction-monitoring system runs today.
Used as the baseline the model has to beat, and kept alongside it in production."""

from __future__ import annotations

import pandas as pd

RULES: dict[str, str] = {
    "R1_large_to_new_payee": "Debit far above the customer's usual amount to a new counterparty",
    "R2_structuring": "Third or later cash deposit just under the reporting threshold within 7 days",
    "R3_rapid_pass_through": "Money sent to a new counterparty soon after a large incoming transfer",
    "R4_card_testing": "Several tiny online payments within the hour",
    "R5_new_device_risky_context": "New device used at night or from abroad",
}


def evaluate(f: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per rule, plus ``alert`` (any rule fired)."""
    debit = f["is_credit"].eq(0)
    out = pd.DataFrame(index=f.index)
    out["R1_large_to_new_payee"] = debit & (f["amount_z"] > 6) & f["new_counterparty"].eq(1)
    out["R2_structuring"] = f["near_threshold"].eq(1) & (f["cash_deposits_near_threshold_7d"] >= 2)
    out["R3_rapid_pass_through"] = (
        debit & (f["credit_sum_6h"] >= 2_000) & f["new_counterparty"].eq(1) & (f["out_to_recent_in_ratio"] >= 0.15)
    )
    out["R4_card_testing"] = f["ch_online"].eq(1) & (f["small_online_count_1h"] >= 3)
    out["R5_new_device_risky_context"] = f["new_device"].eq(1) & (f["night"].eq(1) | f["foreign"].eq(1))
    out["alert"] = out[list(RULES)].any(axis=1)
    return out
