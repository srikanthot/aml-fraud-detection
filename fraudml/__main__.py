"""Command line: simulate data, train and compare models, score a batch.

python -m fraudml train  [--customers 1000] [--days 180] [--seed 7]
python -m fraudml simulate --out data/            # writes transactions.csv, customers.csv
python -m fraudml score --transactions data/transactions.csv --customers data/customers.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fraudml import report as report_mod
from fraudml.simulate import SimConfig, simulate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraudml")
    sub = parser.add_subparsers(dest="command", required=True)

    def sim_args(p):
        p.add_argument("--customers", type=int, default=1000)
        p.add_argument("--days", type=int, default=180)
        p.add_argument("--seed", type=int, default=7)

    p_train = sub.add_parser("train", help="simulate, train, evaluate and save")
    sim_args(p_train)
    p_train.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p_train.add_argument("--reports", type=Path, default=Path("reports"))

    p_sim = sub.add_parser("simulate", help="write synthetic transactions and customers as CSV")
    sim_args(p_sim)
    p_sim.add_argument("--out", type=Path, default=Path("data"))

    p_score = sub.add_parser("score", help="score a CSV of transactions with the saved model")
    p_score.add_argument("--transactions", type=Path, required=True)
    p_score.add_argument("--customers", type=Path, required=True)
    p_score.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    p_score.add_argument("--out", type=Path, default=Path("alerts.csv"))

    args = parser.parse_args(argv)
    if args.command == "train":
        from fraudml.train import run, save

        if args.days < 160:
            parser.error("--days must be at least 160 (120 train + 30 validation + test)")
        result = run(SimConfig(n_customers=args.customers, days=args.days, seed=args.seed))
        save(result, args.artifacts, args.reports)
        report_mod.write(result.report, result.test_scores, args.reports)
        summary = {k: {"pr_auc": v["pr_auc"], **v["at_threshold"]} for k, v in result.report["models"].items()}
        print(json.dumps(summary, indent=2))
    elif args.command == "simulate":
        tx, customers = simulate(SimConfig(n_customers=args.customers, days=args.days, seed=args.seed))
        args.out.mkdir(parents=True, exist_ok=True)
        tx.to_csv(args.out / "transactions.csv", index=False)
        customers.to_csv(args.out / "customers.csv", index=False)
        print(f"{len(tx):,} transactions, {int(tx.is_fraud.sum())} labelled fraud -> {args.out}")
    elif args.command == "score":
        from fraudml.scoring import Scorer

        scorer = Scorer.load(args.model)
        tx = pd.read_csv(args.transactions, keep_default_na=False, na_values=[""])
        customers = pd.read_csv(args.customers)
        scored = scorer.score_transactions(tx, customers)
        alerts = scored[scored["alert"]].sort_values("score", ascending=False)
        alerts.to_csv(args.out, index=False)
        print(f"{len(scored):,} scored, {len(alerts):,} alerts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
