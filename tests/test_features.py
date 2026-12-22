import pandas as pd

from fraudml.features import FEATURES, build_features


def tiny():
    t0 = pd.Timestamp("2026-01-05 10:00")
    rows = [
        ("T1", t0, "C1", 50.0, "online", "debit", "M1", "C1-D0"),
        ("T2", t0 + pd.Timedelta(minutes=10), "C1", 60.0, "online", "debit", "M1", "C1-D0"),
        ("T3", t0 + pd.Timedelta(minutes=20), "C1", 9_500.0, "cash_deposit", "credit", "BRANCH", ""),
        ("T4", t0 + pd.Timedelta(minutes=30), "C1", 9_400.0, "cash_deposit", "credit", "BRANCH", ""),
        ("T5", t0 + pd.Timedelta(hours=3), "C1", 900.0, "transfer", "debit", "P9", "X1"),
        ("T6", t0, "C2", 20.0, "card_present", "debit", "M2", ""),
    ]
    tx = pd.DataFrame(
        rows, columns=["txn_id", "ts", "customer_id", "amount", "channel", "direction", "counterparty", "device_id"]
    )
    tx["country"] = "US"
    customers = pd.DataFrame({"customer_id": ["C1", "C2"], "open_days_before_start": [100, 5]})
    return tx, customers


def test_columns_and_no_missing_values(sim, feats):
    tx, _ = sim
    assert list(feats.columns) == FEATURES
    assert feats.index.equals(tx.index)
    assert not feats.isna().any().any()


def test_windows_only_look_backwards():
    tx, customers = tiny()
    f = build_features(tx, customers).set_index(tx["txn_id"])
    assert f.loc["T1", "txn_count_1h"] == 0  # its own row is not counted
    assert f.loc["T2", "txn_count_1h"] == 1
    assert f.loc["T4", "cash_deposits_near_threshold_7d"] == 1 and f.loc["T4", "near_threshold"] == 1
    assert f.loc["T5", "credit_sum_6h"] == 18_900
    assert f.loc["T6", "txn_count_1h"] == 0  # other customers never leak in


def test_first_seen_flags():
    tx, customers = tiny()
    f = build_features(tx, customers).set_index(tx["txn_id"])
    assert f.loc["T1", "new_counterparty"] == 1 and f.loc["T2", "new_counterparty"] == 0
    assert f.loc["T1", "new_device"] == 1 and f.loc["T2", "new_device"] == 0
    assert f.loc["T3", "new_device"] == 0  # no device on a branch deposit
    assert f.loc["T5", "new_device"] == 1


def test_changing_the_future_does_not_change_the_past():
    tx, customers = tiny()
    before = build_features(tx, customers)
    later = tx.copy()
    later.loc[later.txn_id == "T5", "amount"] = 1_000_000.0
    after = build_features(later, customers)
    earlier = tx.txn_id != "T5"
    pd.testing.assert_frame_equal(before[earlier], after[earlier])
