# Transaction fraud and AML alerting

Ranks bank transactions for investigator review and compares three approaches on the same data: the scenario rules a monitoring team runs today, logistic regression, and gradient boosting. The work covers the parts that decide whether a fraud model is usable: point-in-time features with no look-ahead, a time-based split, a threshold set by the cost of reviews and misses, recall per fraud typology, reason codes for each alert, and drift monitoring.

[![ci](https://github.com/srikanthot/aml-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/srikanthot/aml-fraud-detection/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![sklearn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E)

![Model comparison](docs/overview.png)

## Results (test month, June)

| Model | PR-AUC | Alerts/day | Precision | Recall | Review + miss cost | Recall at 20 reviews/day |
|---|---|---|---|---|---|---|
| Scenario rules | 0.370 | 11.7 | 49% | 64% | $43,665 | 66% |
| Logistic regression | 0.825 | 17.7 | 48% | 95% | $13,580 | 96% |
| **Gradient boosting** | **0.952** | 11.8 | **72%** | 94% | **$11,295** | **99%** |

With about the same number of alerts a day as the rules, gradient boosting catches 94% of fraud instead of 64%, and 72% of its alerts are real instead of 49%. The biggest gain is on account takeover, which the rules mostly miss (33% vs 88%):

![Recall by typology](reports/recall_by_typology.png)

These numbers come from simulated data, where the fraud patterns are cleaner than in a real bank. Treat them as a comparison between methods on the same data, not as what the model would score in production. The full numbers are in [`reports/metrics.json`](reports/metrics.json) and the [model card](reports/model_card.md).

## How it works

**Data** (`fraudml/simulate.py`): 1,000 customers over six months, about 244,000 transactions, 0.44% fraud. Each customer has normal behaviour: spending level, active hours, known devices and payees, occasional travel, salary credits. Four typologies are injected on top:

| Typology | Pattern |
|---|---|
| Account takeover | burst of online transfers to new payees, usually from a new device, often at night or from abroad |
| Structuring | 3-6 cash deposits of $8,500-9,950 within a few days, then a transfer out |
| Mule | large incoming transfer from a new payer, passed on to 2-4 new payees within hours |
| Card testing | 5-15 payments under $5 at different merchants within minutes, then large purchases |

Hard negatives keep the problem honest: a new phone mid-period, app-store micro-payment bursts, a business depositing cash near the threshold, sale proceeds received and paid on the same day, one-off large purchases.

**Features** (`fraudml/features.py`): 24 per transaction, computed only from the customer's earlier transactions (left-closed time windows). Examples: amount against the customer's own history, first time with this counterparty or device, transactions in the last hour, money received in the last 6 hours and the share passed on, near-threshold cash deposits this week. A test changes a future transaction and checks that no earlier feature moves.

**Split**: by time. Train January-April, validation May, test June. A random split would let the model learn a customer's later behaviour.

**Threshold** (`fraudml/metrics.py`): chosen on validation to minimise $15 of analyst time per alert plus $400 per missed case, then applied unchanged to the test month. The report also gives precision and recall for a fixed daily capacity (top 20 transactions a day), which is how investigation teams actually work.

**Rules baseline** (`fraudml/rules.py`): five scenarios (large debit to a new payee, structuring, rapid pass-through, card testing, new device at night or abroad). They stay useful alongside the model: each alert lists the rules that fired.

**Reason codes** (`fraudml/explain.py`): for each alert, the most important features are reset one at a time to a typical legitimate value and the transaction is re-scored. The features whose reset lowers the score most become the reasons, e.g. *"first payment to this counterparty; amount far above this customer's usual debits; unusual time of day"*.

**Monitoring** (`fraudml/monitor.py`): population stability index per feature, training months against the test month. It flags `amount_to_max_ratio` (PSI 0.35). That feature compares each debit with the customer's largest earlier debit, and the largest debit only grows as history builds up, so the feature drifts as customer tenure grows, not because fraud changed. That is the kind of feature to fix or re-baseline before relying on it.

![Alert queue](docs/alert_queue.png)

## Run it

```bash
pip install -e ".[api,ui,dev]"

python -m fraudml train                 # simulate, train, evaluate -> artifacts/ and reports/ (~40 s)
streamlit run ui/app.py                 # model comparison, alert queue with reasons, drift

# batch scoring of raw transactions (features are built from each customer's history)
python -m fraudml simulate --customers 200 --days 60 --out data/
python -m fraudml score --transactions data/transactions.csv --customers data/customers.csv --out alerts.csv

# scoring API for precomputed feature rows
uvicorn fraudml.api:app                 # GET /health, POST /score -> score, alert, rules fired, reasons

pytest --cov                            # 98% coverage
```

CI runs lint and tests on Python 3.11 and 3.12. It then trains at full size, fails if gradient boosting stops clearly beating the rules (on PR-AUC and on cost), and publishes the model card to the job summary.

## Layout

```
fraudml/
  simulate.py   synthetic customers, transactions and fraud typologies
  features.py   point-in-time features
  rules.py      scenario rules baseline
  train.py      time split, models, cost-based threshold, evaluation
  metrics.py    PR-AUC, cost, capacity, recall by typology
  explain.py    permutation importance and per-alert reason codes
  monitor.py    population stability index
  scoring.py    load the model, score features or raw transactions
  api.py        FastAPI scoring service
  report.py     model card and charts
ui/app.py       Streamlit dashboard
reports/        metrics.json, model_card.md, charts from the last run
```

## Limits

- Labels here are complete and immediate. In practice fraud is confirmed weeks later or never, so training labels lag and are partial.
- Scoring needs each customer's recent history; production would serve these features from a feature store.
- The typologies are fixed. Real fraudsters adapt to the controls, which is why the drift and per-typology recall views matter.
