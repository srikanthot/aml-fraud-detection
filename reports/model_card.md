# Model card: transaction fraud and AML alerting

**Use**: rank transactions for investigator review; alerts above the threshold go to the queue.
**Not for**: automatic blocking or account closure without human review.

## Data
- 244,157 synthetic transactions, 1,000 customers, fraud rate 0.44%
- Train Jan-Apr (596 frauds), validation May (216), test June (268)

## Results on the test month
Threshold chosen on validation to minimise $15 per alert + $400 per missed case. Capacity column: recall if analysts review the top 20 transactions a day.

| Model | PR-AUC | Alerts/day | Precision | Recall | Cost | Recall at capacity |
|---|---|---|---|---|---|---|
| Scenario rules | 0.370 | 11.7 | 49% | 64% | $43,665 | 66% |
| Logistic regression | 0.825 | 17.7 | 48% | 95% | $13,580 | 96% |
| Gradient boosting | 0.952 | 11.8 | 72% | 94% | $11,295 | 99% |

Most important features (permutation importance): `new_device`, `log_amount`, `new_counterparty`, `cash_deposits_near_threshold_7d`, `ch_card_present`, `amount_z`.

## Monitoring
Largest train-to-test shifts (PSI): `amount_to_max_ratio` 0.35 (investigate), `account_age_days` 0.06 (stable), `amount_z` 0.06 (stable).

## Limits
- The data is simulated. Real fraud is noisier and adapts to the controls, so expect lower numbers.
- Labels are complete here; in production many frauds are confirmed weeks later or never.
- Features need each customer's recent history at scoring time (a feature store in production).
