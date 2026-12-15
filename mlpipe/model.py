"""Logistic regression, written out by hand (standard library only)."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

from .data import CONTRACTS

NUMERIC = ["tenure_months", "monthly_charges", "support_calls"]


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


class ChurnModel:
    def __init__(self):
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}
        self.weights: List[float] = []

    def _x(self, row) -> List[float]:
        x = [1.0]
        x += [(float(row[f]) - self.means[f]) / self.stds[f] for f in NUMERIC]
        x += [1.0 if row["contract"] == c else 0.0 for c in CONTRACTS[1:]]   # one-hot, month-to-month = baseline
        return x

    def fit(self, rows, epochs: int = 300, lr: float = 0.3, l2: float = 1e-3) -> "ChurnModel":
        for f in NUMERIC:
            vals = [float(r[f]) for r in rows]
            m = sum(vals) / len(vals)
            self.means[f] = m
            self.stds[f] = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
        X = [self._x(r) for r in rows]
        y = [r["churned"] for r in rows]
        w = [0.0] * len(X[0])
        n = len(X)
        for _ in range(epochs):                       # full-batch gradient descent
            grad = [0.0] * len(w)
            for xi, yi in zip(X, y):
                err = _sigmoid(sum(a * b for a, b in zip(w, xi))) - yi
                for j, v in enumerate(xi):
                    grad[j] += err * v
            w = [wj - lr * (gj / n + l2 * wj * (j > 0)) for j, (wj, gj) in enumerate(zip(w, grad))]
        self.weights = w
        return self

    def predict_proba(self, rows) -> List[float]:
        return [_sigmoid(sum(a * b for a, b in zip(self.weights, self._x(r)))) for r in rows]

    def to_dict(self):
        return {"means": self.means, "stds": self.stds, "weights": self.weights}

    @classmethod
    def from_dict(cls, d) -> "ChurnModel":
        m = cls()
        m.means, m.stds, m.weights = d["means"], d["stds"], d["weights"]
        return m


def auc(y: Sequence[int], p: Sequence[float]) -> float:
    """Area under the ROC curve via ranks (Mann-Whitney U), ties averaged."""
    pairs = sorted(zip(p, y))
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    pos = sum(y)
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rank_sum = sum(r for r, (_, label) in zip(ranks, pairs) if label == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def brier(y: Sequence[int], p: Sequence[float]) -> float:
    return sum((pi - yi) ** 2 for yi, pi in zip(y, p)) / len(y)
