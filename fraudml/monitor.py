"""Population stability index (PSI): has the input distribution moved since training?
Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 investigate before trusting scores."""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float) -> str:
    return "stable" if value < 0.1 else ("watch" if value < 0.25 else "investigate")


def psi_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = [{"feature": c, "psi": round(psi(reference[c], current[c]), 4)} for c in reference.columns]
    table = pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
    table["status"] = table["psi"].map(status)
    return table
