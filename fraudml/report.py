"""Model card and charts written from a training run."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

LABELS = {
    "rules": "Scenario rules",
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
}


def pr_chart(scores: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=130)
    from fraudml.rules import RULES

    rule_score = scores["rules_fired"].str.count(",").add(scores["rules_fired"].ne("").astype(int))
    curves = {"rules": rule_score, **{m: scores[f"score_{m}"] for m in ("logistic_regression", "gradient_boosting")}}
    for name, s in curves.items():
        p, r, _ = precision_recall_curve(scores["is_fraud"], s)
        ax.plot(r, p, label=LABELS[name], linewidth=1.8)
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_title(f"Test month: precision-recall ({len(RULES)} rules vs models)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def typology_chart(report: dict, path: Path) -> None:
    models = ["rules", "logistic_regression", "gradient_boosting"]
    table = pd.DataFrame({LABELS[m]: report["models"][m]["recall_by_typology"] for m in models})
    ax = table.plot.bar(figsize=(6.4, 4.2), rot=0, width=0.8)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    ax.set_ylabel("Recall at the chosen threshold")
    ax.set_ylim(0, 1.05)
    ax.set_title("Fraud caught by typology (test month)")
    ax.grid(axis="y", alpha=0.3)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=130)
    plt.close(ax.figure)


def model_card(report: dict) -> str:
    d = report["data"]
    rows = []
    for name in ("rules", "logistic_regression", "gradient_boosting"):
        m = report["models"][name]
        t, c = m["at_threshold"], m["at_capacity"]
        rows.append(
            f"| {LABELS[name]} | {m['pr_auc']:.3f} | {t['alerts_per_day']} | {t['precision']:.0%} | {t['recall']:.0%}"
            f" | ${t['cost']:,} | {c['recall']:.0%} |"
        )
    importance = ", ".join(f"`{f['feature']}`" for f in report["feature_importance"][:6])
    drift = [f"`{r['feature']}` {r['psi']:.2f} ({r['status']})" for r in report["drift_train_vs_test"][:3]]
    return (
        "\n".join(
            [
                "# Model card: transaction fraud and AML alerting",
                "",
                "**Use**: rank transactions for investigator review; alerts above the threshold go to the queue.",
                "**Not for**: automatic blocking or account closure without human review.",
                "",
                "## Data",
                f"- {d['transactions']:,} synthetic transactions, {d['customers']:,} customers, "
                f"fraud rate {d['fraud_rate']:.2%}",
                f"- Train Jan-Apr ({d['train']['frauds']} frauds), validation May ({d['validation']['frauds']}), "
                f"test June ({d['test']['frauds']})",
                "",
                "## Results on the test month",
                f"Threshold chosen on validation to minimise ${report['costs']['review_per_alert']:.0f} per alert + "
                f"${report['costs']['missed_case']:.0f} per missed case. Capacity column: recall if analysts review "
                f"the top {report['daily_capacity']} transactions a day.",
                "",
                "| Model | PR-AUC | Alerts/day | Precision | Recall | Cost | Recall at capacity |",
                "|---|---|---|---|---|---|---|",
                *rows,
                "",
                f"Most important features (permutation importance): {importance}.",
                "",
                "## Monitoring",
                f"Largest train-to-test shifts (PSI): {', '.join(drift)}.",
                "",
                "## Limits",
                "- The data is simulated. Real fraud is noisier and adapts to the controls, so expect lower numbers.",
                "- Labels are complete here; in production many frauds are confirmed weeks later or never.",
                "- Features need each customer's recent history at scoring time (a feature store in production).",
            ]
        )
        + "\n"
    )


def write(report: dict, scores: pd.DataFrame, reports: Path) -> None:
    reports.mkdir(parents=True, exist_ok=True)
    pr_chart(scores, reports / "pr_curves.png")
    typology_chart(report, reports / "recall_by_typology.png")
    (reports / "model_card.md").write_text(model_card(report))
