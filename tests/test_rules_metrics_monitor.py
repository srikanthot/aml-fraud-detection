import numpy as np
import pandas as pd

from fraudml import metrics, rules
from fraudml.features import FEATURES
from fraudml.monitor import psi, psi_table, status


def row(**kw):
    base = dict.fromkeys(FEATURES, 0.0)
    base.update(kw)
    return base


def test_each_rule_fires_on_its_pattern():
    f = pd.DataFrame(
        [
            row(amount_z=9, new_counterparty=1),
            row(near_threshold=1, cash_deposits_near_threshold_7d=2, is_credit=1),
            row(credit_sum_6h=5_000, new_counterparty=1, out_to_recent_in_ratio=0.4),
            row(ch_online=1, small_online_count_1h=4),
            row(new_device=1, night=1),
            row(amount_z=1),
        ]
    )
    out = rules.evaluate(f)
    expected = list(rules.RULES)
    for i, rule in enumerate(expected):
        assert out.loc[i, rule] and out.loc[i, "alert"]
    assert not out.loc[5, "alert"]


def test_cost_and_threshold():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert metrics.cost(y, score >= 0.5) == 2 * metrics.REVIEW_COST
    assert metrics.cost(y, score >= 2) == 2 * metrics.MISSED_COST
    assert metrics.best_threshold(y, score) == 0.8
    assert metrics.best_threshold(np.array([0, 0]), np.array([0.1, 0.2])) > 0.2


def test_capacity_and_typology():
    y = np.array([1, 0, 1, 0])
    score = np.array([0.9, 0.8, 0.1, 0.2])
    assert metrics.at_capacity(y, score, 2) == {"k": 2, "precision": 0.5, "recall": 0.5}
    typ = pd.Series(["mule", "", "mule", ""])
    assert metrics.recall_by_typology(typ, score > 0.5) == {"mule": 0.5}
    stats = metrics.at_threshold(y, score > 0.5, days=2)
    assert stats["alerts_per_day"] == 1.0 and stats["precision"] == 0.5


def test_psi():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, pd.Series(rng.normal(0, 1, 5000))) < 0.02
    assert psi(a, pd.Series(rng.normal(1.5, 1, 5000))) > 0.25
    assert psi(pd.Series([1.0] * 10), pd.Series([1.0] * 10)) == 0.0
    assert [status(x) for x in (0.05, 0.2, 0.4)] == ["stable", "watch", "investigate"]
    table = psi_table(pd.DataFrame({"a": a}), pd.DataFrame({"a": a + 2}))
    assert table.loc[0, "status"] == "investigate"
