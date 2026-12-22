"""Streamlit dashboard: model comparison, the alert queue an investigator would
work, and drift between training and the test month.

    streamlit run ui/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fraudml import report as report_mod  # noqa: E402
from fraudml.features import FEATURES  # noqa: E402
from fraudml.monitor import psi  # noqa: E402
from fraudml.scoring import Scorer  # noqa: E402

ARTIFACTS, REPORTS = ROOT / "artifacts", ROOT / "reports"
st.set_page_config(page_title="Fraud and AML alerting", layout="wide")


def train_now() -> None:
    from fraudml.simulate import SimConfig
    from fraudml.train import run, save

    with st.spinner("Simulating six months of transactions and training (about a minute)"):
        result = run(SimConfig())
        save(result, ARTIFACTS, REPORTS)
        report_mod.write(result.report, result.test_scores, REPORTS)
    st.cache_data.clear()
    st.cache_resource.clear()


@st.cache_resource
def load_scorer() -> Scorer:
    return Scorer.load(ARTIFACTS / "model.joblib")


@st.cache_data
def load_scores() -> pd.DataFrame:
    scores = pd.read_parquet(ARTIFACTS / "test_scores.parquet")
    out = load_scorer().score_features(scores)
    return scores.join(out[["score", "alert", "reasons"]])


st.title("Transaction fraud and AML alerting")
if not (ARTIFACTS / "model.joblib").exists():
    st.info("No trained model yet.")
    if st.button("Train now"):
        train_now()
        st.rerun()
    st.stop()

report = json.loads((REPORTS / "metrics.json").read_text())
scores = load_scores()
scorer = load_scorer()

overview, queue, drift = st.tabs(["Model comparison", "Alert queue", "Drift"])

with overview:
    d = report["data"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f"{d['transactions']:,}")
    c2.metric("Fraud rate", f"{d['fraud_rate']:.2%}")
    c3.metric("Test-month frauds", d["test"]["frauds"])
    c4.metric("Alert threshold", f"{scorer.threshold:.3f}")
    rows = []
    for name, m in report["models"].items():
        t = m["at_threshold"]
        rows.append(
            {
                "model": report_mod.LABELS[name],
                "PR-AUC": m["pr_auc"],
                "alerts/day": t["alerts_per_day"],
                "precision": t["precision"],
                "recall": t["recall"],
                "cost ($)": t["cost"],
                f"recall at {report['daily_capacity']}/day": m["at_capacity"]["recall"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    left, right = st.columns(2)
    left.image(str(REPORTS / "pr_curves.png"))
    right.image(str(REPORTS / "recall_by_typology.png"))
    st.subheader("Most important features")
    st.bar_chart(pd.DataFrame(report["feature_importance"]).set_index("feature"))

with queue:
    alerts = scores[scores["alert"]].sort_values("score", ascending=False)
    st.caption(
        f"{len(alerts)} alerts in the test month ({len(alerts) / 30:.1f} a day). "
        "The label column is ground truth from the simulation, shown here to judge the model."
    )
    typ = st.multiselect("Typology", sorted(t for t in scores["typology"].unique() if t) + ["(legitimate)"])
    view = alerts
    if typ:
        view = view[view["typology"].replace("", "(legitimate)").isin(typ)]
    st.dataframe(
        view[["txn_id", "ts", "customer_id", "amount", "channel", "score", "reasons", "rules_fired", "typology"]]
        .rename(columns={"typology": "label"})
        .head(500),
        hide_index=True,
        use_container_width=True,
        column_config={"score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")},
    )
    missed = scores[(scores["is_fraud"] == 1) & ~scores["alert"]]
    with st.expander(f"Missed frauds ({len(missed)})"):
        st.dataframe(
            missed[["txn_id", "customer_id", "amount", "channel", "typology", "score_gradient_boosting"]],
            hide_index=True,
            use_container_width=True,
        )

with drift:
    st.caption("Population stability index, training months vs test month. Above 0.25: investigate.")
    st.dataframe(pd.DataFrame(report["drift_train_vs_test"]), hide_index=True, use_container_width=True)
    feature = st.selectbox(
        "Compare a feature across weeks of the test month", FEATURES, index=FEATURES.index("amount_z")
    )
    weekly = scores.assign(week=scores["ts"].dt.isocalendar().week)
    first = weekly[weekly["week"] == weekly["week"].min()][feature]
    st.line_chart(weekly.groupby("week")[feature].apply(lambda s: psi(first, s)).rename("PSI vs first week"))
