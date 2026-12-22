import json

import pandas as pd
import pytest

from fraudml.scoring import Scorer


def test_report_compares_all_three(trained):
    result, _ = trained
    models = result.report["models"]
    assert set(models) == {"rules", "logistic_regression", "gradient_boosting"}
    assert models["gradient_boosting"]["pr_auc"] > models["rules"]["pr_auc"]
    assert 0 < result.threshold < 1
    assert result.report["data"]["test"]["frauds"] > 0


def test_saved_artifacts_load_and_score(trained):
    result, root = trained
    scorer = Scorer.load(root / "artifacts" / "model.joblib")
    scores = pd.read_parquet(root / "artifacts" / "test_scores.parquet")
    out = scorer.score_features(scores)
    assert out["score"].between(0, 1).all()
    alerts = out[out["alert"]]
    assert len(alerts) and alerts["reasons"].ne("").mean() > 0.8
    assert out.loc[~out["alert"], "reasons"].eq("").all()
    report = json.loads((root / "reports" / "metrics.json").read_text())
    assert report["chosen_model"] == "gradient_boosting"


def test_missing_features_rejected(trained):
    _, root = trained
    scorer = Scorer.load(root / "artifacts" / "model.joblib")
    with pytest.raises(ValueError, match="missing features"):
        scorer.score_features(pd.DataFrame([{"log_amount": 3.0}]))


def test_score_raw_transactions(trained, sim):
    _, root = trained
    tx, customers = sim
    scorer = Scorer.load(root / "artifacts" / "model.joblib")
    sample = tx[tx.customer_id.isin(tx.customer_id.unique()[:30])].copy()
    sample["ts"] = sample["ts"].astype(str)
    out = scorer.score_transactions(sample, customers)
    assert len(out) == len(sample) and {"score", "alert", "reasons"} <= set(out.columns)


def test_reports_written(trained, tmp_path):
    from fraudml import report

    result, _ = trained
    report.write(result.report, result.test_scores, tmp_path)
    card = (tmp_path / "model_card.md").read_text()
    assert "| Gradient boosting |" in card and "Limits" in card
    assert (tmp_path / "pr_curves.png").stat().st_size > 10_000
