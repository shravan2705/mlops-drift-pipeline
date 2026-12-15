"""Synthetic customer-churn data, with drift you can switch on week by week.

Features: tenure_months, monthly_charges, support_calls, contract
Label:    churned (1) or stayed (0)

Weeks 1-3  normal
Weeks 4-5  DATA drift: a price rise moves monthly_charges up (inputs change, the rules don't)
Weeks 6+   CONCEPT drift: a competitor launches a loyalty offer and poaches long-time, high-paying
           customers. The inputs look the same, but the rules linking them to churn change:
           long tenure used to mean "safe", now it means "at risk".
"""
from __future__ import annotations

import math
import random
from typing import Dict, List

CONTRACTS = ["month-to-month", "one-year", "two-year"]
FEATURES = ["tenure_months", "monthly_charges", "support_calls", "contract"]

Row = Dict[str, object]


def regime(week: int) -> Dict[str, float]:
    r = {"price_shift": 0.0, "tenure_effect": -0.04, "charges_effect": 0.02}
    if week >= 4:
        r["price_shift"] = 25.0
    if week >= 6:
        r["tenure_effect"], r["charges_effect"] = 0.03, 0.04
    return r


def make_rows(n: int, week: int, seed: int) -> List[Row]:
    rng = random.Random(seed * 1000 + week)
    r = regime(week)
    rows = []
    for _ in range(n):
        tenure = rng.randint(1, 72)
        charges = min(150.0, max(20.0, rng.gauss(65 + r["price_shift"], 20)))
        calls = rng.choices(range(8), weights=[30, 25, 18, 11, 7, 5, 3, 1])[0]
        contract = rng.choices(CONTRACTS, weights=[55, 25, 20])[0]
        contract_effect = {"month-to-month": 1.0, "one-year": 0.0, "two-year": -1.2}[contract]
        logit = (-3.04 + r["tenure_effect"] * (tenure - 36) + r["charges_effect"] * (charges - 65)
                 + 0.35 * calls + contract_effect)
        churned = 1 if rng.random() < 1 / (1 + math.exp(-logit)) else 0
        rows.append({"tenure_months": tenure, "monthly_charges": round(charges, 2), "support_calls": calls,
                     "contract": contract, "churned": churned})
    return rows
