"""Drift detection with the Population Stability Index (PSI).

PSI compares how values are spread across bins in a reference set vs a new batch:
    PSI = sum over bins of (new% - ref%) * ln(new% / ref%)
Rule of thumb: < 0.10 stable, 0.10-0.25 watch, > 0.25 significant drift.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence

WARN, ALERT = 0.10, 0.25
EPS = 1e-4


def quantile_edges(values: Sequence[float], bins: int = 10) -> List[float]:
    s = sorted(values)
    edges = [s[int(len(s) * k / bins)] for k in range(1, bins)]
    return sorted(set(edges))


def _bin_shares(values, edges) -> List[float]:
    counts = [0] * (len(edges) + 1)
    for v in values:
        i = 0
        while i < len(edges) and v > edges[i]:
            i += 1
        counts[i] += 1
    return [c / len(values) for c in counts]


def psi_numeric(ref: Sequence[float], new: Sequence[float], bins: int = 10) -> float:
    edges = quantile_edges(ref, bins)
    return _psi(_bin_shares(ref, edges), _bin_shares(new, edges))


def psi_categorical(ref: Sequence[str], new: Sequence[str]) -> float:
    cats = sorted(set(ref) | set(new))
    rc, nc = Counter(ref), Counter(new)
    return _psi([rc[c] / len(ref) for c in cats], [nc[c] / len(new) for c in cats])


def _psi(ref_shares, new_shares) -> float:
    total = 0.0
    for r, n in zip(ref_shares, new_shares):
        r, n = max(r, EPS), max(n, EPS)
        total += (n - r) * math.log(n / r)
    return round(total, 4)


def level(psi: float) -> str:
    return "ALERT" if psi > ALERT else "warn" if psi > WARN else "ok"


def drift_report(ref_rows, new_rows, ref_pred, new_pred) -> Dict[str, float]:
    out = {}
    for f in ("tenure_months", "monthly_charges", "support_calls"):
        out[f] = psi_numeric([r[f] for r in ref_rows], [r[f] for r in new_rows])
    out["contract"] = psi_categorical([r["contract"] for r in ref_rows], [r["contract"] for r in new_rows])
    out["prediction"] = psi_numeric(ref_pred, new_pred)
    return out
