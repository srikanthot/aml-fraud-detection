"""Synthetic bank transactions with labelled fraud and money-laundering patterns.

Normal activity is generated per customer (spending level, active hours, known
devices and payees, occasional travel and large purchases). Four typologies are
injected on top of it:

* account_takeover - a burst of online transfers from a new device to new payees,
  often at night and from abroad, for several times the usual amount
* structuring      - several cash deposits just under the 10,000 reporting
  threshold within a few days, then a transfer out
* mule             - a large incoming transfer from a new payer, passed on to new
  payees within hours
* card_testing     - many tiny online card payments at different merchants within
  minutes, then one or two large purchases

Hard negatives (legitimate travel, one-off large purchases, a business depositing
cash close to the threshold once) keep the problem from being trivially separable.
All data is generated; nothing comes from a real bank.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

START = pd.Timestamp("2026-01-01")
TYPOLOGIES = ("account_takeover", "structuring", "mule", "card_testing")
CHANNELS = ("card_present", "online", "transfer", "atm", "cash_deposit")
REPORTING_THRESHOLD = 10_000.0


@dataclass(frozen=True)
class SimConfig:
    n_customers: int = 1000
    days: int = 180
    seed: int = 7
    # share of customers hit by each typology over the whole period
    ato_rate: float = 0.08
    structuring_rate: float = 0.04
    mule_rate: float = 0.04
    card_testing_rate: float = 0.05


def _customers(cfg: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg.n_customers
    business = rng.random(n) < 0.15
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "segment": np.where(business, "business", "retail"),
            "typical_amount": np.round(rng.lognormal(np.where(business, 5.6, 4.0), 0.5), 2),
            "daily_rate": np.where(business, rng.uniform(1.5, 4.0, n), rng.uniform(0.3, 1.8, n)),
            "open_days_before_start": rng.integers(30, 3000, n),
            "n_devices": rng.integers(1, 3, n),
            "n_payees": rng.integers(4, 20, n),
        }
    )


def _normal(cust, cfg: SimConfig, rng: np.random.Generator) -> list[dict]:
    rows: list[dict] = []
    cid = cust.customer_id
    devices = [f"{cid}-D{i}" for i in range(cust.n_devices)]
    upgrade_day = int(rng.integers(0, cfg.days)) if rng.random() < 0.35 else None  # new phone mid-period
    payees = [f"P{rng.integers(0, 50_000):05d}" for _ in range(cust.n_payees)]
    channel_p = [0.25, 0.25, 0.3, 0.05, 0.15] if cust.segment == "business" else [0.45, 0.3, 0.12, 0.1, 0.03]
    n_txn = rng.poisson(cust.daily_rate * cfg.days)
    days = rng.integers(0, cfg.days, n_txn)
    # most people are active in the day; some keep late hours
    center = rng.normal(23.5, 1.5) if rng.random() < 0.06 else rng.normal(14, 1.5)
    hours = rng.normal(center, rng.uniform(2.5, 4.0), n_txn) % 24
    travel_days = set(rng.integers(0, cfg.days, rng.integers(0, 2) * rng.integers(3, 8)).tolist())
    for d, h in zip(days, hours, strict=True):
        d = int(d)
        channel = CHANNELS[rng.choice(5, p=channel_p)]
        amount = rng.lognormal(np.log(cust.typical_amount), 0.7)
        if channel == "cash_deposit" and cust.segment == "business":
            amount = rng.uniform(500, 7_500)
            if rng.random() < 0.05:  # hard negative: legitimate deposit near the threshold
                amount = rng.uniform(8_500, 9_950)
        if channel in ("card_present", "online"):
            # merchants follow a long tail, so new merchants are common for honest customers
            counterparty = f"M{min(int(rng.zipf(1.3)), 999_999):06d}"
        elif rng.random() < 0.08:
            counterparty = f"P{rng.integers(0, 50_000):05d}"
        else:
            counterparty = rng.choice(payees)
        if rng.random() < 0.006:  # hard negative: one-off large purchase or transfer to someone new
            amount *= rng.uniform(4, 15)
            counterparty = f"P{rng.integers(0, 50_000):05d}"
        device = ""
        if channel in ("online", "transfer"):
            device = f"{cid}-NEW" if upgrade_day is not None and d >= upgrade_day else rng.choice(devices)
        rows.append(
            {
                "ts": START + pd.Timedelta(days=d, hours=float(h)),
                "customer_id": cid,
                "amount": round(float(amount), 2),
                "channel": channel,
                "direction": "credit" if channel == "cash_deposit" else "debit",
                "counterparty": counterparty,
                "device_id": device,
                "country": "MX" if d in travel_days else "US",
                "is_fraud": 0,
                "typology": "",
            }
        )
    # hard negative: a burst of small app-store style payments
    if rng.random() < 0.08:
        t0 = START + pd.Timedelta(days=int(rng.integers(0, cfg.days)), hours=float(rng.uniform(8, 23)))
        for _ in range(rng.integers(3, 8)):
            rows.append(
                {
                    "ts": t0 + pd.Timedelta(minutes=float(rng.uniform(0, 40))),
                    "customer_id": cid,
                    "amount": round(float(rng.choice([0.99, 1.99, 2.99, 4.99])), 2),
                    "channel": "online",
                    "direction": "debit",
                    "counterparty": f"M{rng.integers(0, 40):06d}",
                    "device_id": rng.choice(devices),
                    "country": "US",
                    "is_fraud": 0,
                    "typology": "",
                }
            )
    # hard negative: proceeds of a sale received and paid on within hours
    if rng.random() < 0.03:
        t0 = START + pd.Timedelta(days=int(rng.integers(0, cfg.days)), hours=float(rng.uniform(9, 16)))
        received = rng.uniform(3_000, 12_000)
        rows.append(
            {
                "ts": t0,
                "customer_id": cid,
                "amount": round(float(received), 2),
                "channel": "transfer",
                "direction": "credit",
                "counterparty": f"P{rng.integers(0, 50_000):05d}",
                "device_id": "",
                "country": "US",
                "is_fraud": 0,
                "typology": "",
            }
        )
        rows.append(
            {
                "ts": t0 + pd.Timedelta(hours=float(rng.uniform(1, 5))),
                "customer_id": cid,
                "amount": round(float(received * rng.uniform(0.5, 0.95)), 2),
                "channel": "transfer",
                "direction": "debit",
                "counterparty": f"P{rng.integers(0, 50_000):05d}",
                "device_id": rng.choice(devices),
                "country": "US",
                "is_fraud": 0,
                "typology": "",
            }
        )
    # salary or revenue credit each month
    for m in range(cfg.days // 30):
        rows.append(
            {
                "ts": START + pd.Timedelta(days=m * 30 + 1, hours=9),
                "customer_id": cid,
                "amount": round(float(cust.typical_amount * rng.uniform(25, 40)), 2),
                "channel": "transfer",
                "direction": "credit",
                "counterparty": f"EMP{cid}",
                "device_id": "",
                "country": "US",
                "is_fraud": 0,
                "typology": "",
            }
        )
    return rows


def _row(ts, cid, amount, channel, direction, counterparty, device, country, typology) -> dict:
    return {
        "ts": ts,
        "customer_id": cid,
        "amount": round(float(amount), 2),
        "channel": channel,
        "direction": direction,
        "counterparty": counterparty,
        "device_id": device,
        "country": country,
        "is_fraud": 1,
        "typology": typology,
    }


def _ato(cust, cfg, rng) -> list[dict]:
    hour = float(rng.choice([1, 2, 3, 4, 10, 13, 17, 20]))
    t0 = START + pd.Timedelta(days=int(rng.integers(20, cfg.days)), hours=hour)
    # most takeovers come from a new device; some hijack a session on a known one
    device = f"X{rng.integers(0, 10**6):06d}" if rng.random() < 0.75 else f"{cust.customer_id}-D0"
    country = rng.choice(["US", "RO", "NG", "BR"], p=[0.6, 0.15, 0.1, 0.15])
    return [
        _row(
            t0 + pd.Timedelta(minutes=float(rng.uniform(0, 180))),
            cust.customer_id,
            cust.typical_amount * rng.uniform(1.5, 10),
            rng.choice(["online", "transfer"]),
            "debit",
            f"P{rng.integers(50_000, 60_000)}",
            device,
            country,
            "account_takeover",
        )
        for _ in range(rng.integers(1, 5))
    ]


def _structuring(cust, cfg, rng) -> list[dict]:
    t0 = START + pd.Timedelta(days=int(rng.integers(20, cfg.days - 5)), hours=10)
    rows = [
        _row(
            t0 + pd.Timedelta(days=float(rng.uniform(0, 4)), hours=float(rng.uniform(0, 7))),
            cust.customer_id,
            rng.uniform(8_500, 9_950),
            "cash_deposit",
            "credit",
            "BRANCH",
            "",
            "US",
            "structuring",
        )
        for _ in range(rng.integers(3, 7))
    ]
    total = sum(r["amount"] for r in rows)
    rows.append(
        _row(
            max(r["ts"] for r in rows) + pd.Timedelta(hours=float(rng.uniform(2, 30))),
            cust.customer_id,
            total * rng.uniform(0.8, 0.95),
            "transfer",
            "debit",
            f"P{rng.integers(60_000, 70_000)}",
            f"{cust.customer_id}-D0",
            "US",
            "structuring",
        )
    )
    return rows


def _mule(cust, cfg, rng) -> list[dict]:
    t0 = START + pd.Timedelta(days=int(rng.integers(20, cfg.days)), hours=float(rng.uniform(8, 20)))
    incoming = rng.uniform(2_000, 15_000)
    rows = [
        _row(t0, cust.customer_id, incoming, "transfer", "credit", f"P{rng.integers(70_000, 80_000)}", "", "US", "mule")
    ]
    parts = rng.integers(2, 5)
    for share in rng.dirichlet(np.ones(parts)) * rng.uniform(0.8, 0.95):
        rows.append(
            _row(
                t0 + pd.Timedelta(hours=float(rng.uniform(0.2, 6))),
                cust.customer_id,
                incoming * share,
                "transfer",
                "debit",
                f"P{rng.integers(80_000, 90_000)}",
                f"{cust.customer_id}-D0",
                "US",
                "mule",
            )
        )
    return rows


def _card_testing(cust, cfg, rng) -> list[dict]:
    t0 = START + pd.Timedelta(days=int(rng.integers(20, cfg.days)), hours=float(rng.uniform(0, 24)))
    rows = [
        _row(
            t0 + pd.Timedelta(minutes=float(rng.uniform(0, 30))),
            cust.customer_id,
            rng.uniform(0.5, 5),
            "online",
            "debit",
            f"M{rng.integers(0, 10**6):06d}",
            f"X{rng.integers(0, 10**6):06d}",
            "US",
            "card_testing",
        )
        for _ in range(rng.integers(5, 16))
    ]
    for _ in range(rng.integers(1, 3)):
        rows.append(
            _row(
                t0 + pd.Timedelta(minutes=float(rng.uniform(30, 90))),
                cust.customer_id,
                rng.uniform(300, 2_500),
                "online",
                "debit",
                f"M{rng.integers(0, 10**6):06d}",
                f"X{rng.integers(0, 10**6):06d}",
                "US",
                "card_testing",
            )
        )
    return rows


def simulate(cfg: SimConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (transactions, customers), transactions sorted by time with a stable txn_id."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    customers = _customers(cfg, rng)
    rows: list[dict] = []
    injectors = (
        (_ato, cfg.ato_rate),
        (_structuring, cfg.structuring_rate),
        (_mule, cfg.mule_rate),
        (_card_testing, cfg.card_testing_rate),
    )
    for cust in customers.itertuples(index=False):
        rows += _normal(cust, cfg, rng)
        for inject, rate in injectors:
            if rng.random() < rate:
                rows += inject(cust, cfg, rng)
    tx = pd.DataFrame(rows)
    tx = tx[tx.ts < START + pd.Timedelta(days=cfg.days)]
    tx = tx.sort_values(["ts", "customer_id"], kind="stable").reset_index(drop=True)
    tx.insert(0, "txn_id", [f"T{i:07d}" for i in range(len(tx))])
    return tx, customers
