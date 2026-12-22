import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraudml import __main__ as cli
from fraudml import api


@pytest.fixture()
def client(trained, monkeypatch):
    _, root = trained
    monkeypatch.setenv("MODEL_PATH", str(root / "artifacts" / "model.joblib"))
    api.scorer.cache_clear()
    yield TestClient(api.app)
    api.scorer.cache_clear()


def test_health_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "none.joblib"))
    api.scorer.cache_clear()
    assert TestClient(api.app).get("/health").status_code == 503
    api.scorer.cache_clear()


def test_health_and_score(client, trained):
    result, _ = trained
    assert client.get("/health").json()["status"] == "ok"
    scores = result.test_scores
    top = scores.sort_values("score_gradient_boosting").tail(2)[api.FEATURES]
    body = client.post("/score", json={"rows": top.to_dict("records")}).json()
    assert len(body) == 2 and body[-1]["alert"] and body[-1]["reasons"]


def test_score_validation(client):
    assert client.post("/score", json={"rows": []}).status_code == 422
    assert client.post("/score", json={"rows": [{"log_amount": 1.0}]}).status_code == 422


def test_cli_simulate_and_score(trained, tmp_path, capsys):
    _, root = trained
    assert cli.main(["simulate", "--customers", "40", "--days", "30", "--out", str(tmp_path)]) == 0
    out = tmp_path / "alerts.csv"
    assert (
        cli.main(
            [
                "score",
                "--transactions",
                str(tmp_path / "transactions.csv"),
                "--customers",
                str(tmp_path / "customers.csv"),
                "--model",
                str(root / "artifacts" / "model.joblib"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert "scored" in capsys.readouterr().out
    assert set(pd.read_csv(out).columns) >= {"txn_id", "score", "reasons"}


def test_cli_train_rejects_short_period():
    with pytest.raises(SystemExit):
        cli.main(["train", "--days", "90"])
