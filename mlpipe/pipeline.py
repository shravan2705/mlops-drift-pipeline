"""The MLOps loop: train -> register -> promote -> serve weekly batches -> monitor -> retrain -> gate -> promote."""
from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Any, Dict, List

from .data import make_rows
from .drift import ALERT, drift_report, level
from .model import ChurnModel, auc, brier
from .registry import Registry, fingerprint

BATCH = 1000
MIN_AUC = 0.70            # a model must at least do this to serve
PERF_DROP = 0.10          # retrain when live AUC falls this far below the model's validation AUC
                          # (weekly AUC on 1,000 rows moves by about +-0.05 from noise alone)
PROMOTE_MARGIN = 0.01     # a challenger must beat the champion by this much


def _split(rows, frac, seed):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    cut = int(len(rows) * frac)
    return rows[:cut], rows[cut:]


def _evaluate(model, rows) -> Dict[str, float]:
    p = model.predict_proba(rows)
    y = [r["churned"] for r in rows]
    return {"auc": round(auc(y, p), 4), "brier": round(brier(y, p), 4)}


def run(weeks: int = 10, seed: int = 7, retrain: bool = True, out: Path = Path("artifacts"),
        log=print) -> Dict[str, Any]:
    if out.exists():
        shutil.rmtree(out)
    reg = Registry(out / "registry")

    # Week 0: initial training
    train, valid = _split(make_rows(4 * BATCH, week=0, seed=seed), 0.75, seed)
    model = ChurnModel().fit(train)
    metrics = _evaluate(model, valid)
    v = reg.register(model, metrics, {"trained_week": 0, "train_rows": len(train), "data": fingerprint(train)})
    if metrics["auc"] < MIN_AUC:
        raise RuntimeError(f"initial model AUC {metrics['auc']} is below {MIN_AUC}")
    reg.set_stage(v, "production", f"initial model, validation AUC {metrics['auc']}", week=0)
    log(f"week 0  trained v{v} on {len(train)} rows (data {fingerprint(train)}), validation AUC {metrics['auc']}, "
        f"Brier {metrics['brier']} -> production")

    reference = {"rows": train, "pred": model.predict_proba(train), "auc": metrics["auc"]}
    served: Dict[int, Dict[str, Any]] = {}     # week -> rows + predictions; labels arrive a week later
    timeline: List[Dict[str, Any]] = []

    log("\nweek  model  PSI charges  PSI calls  PSI contract  PSI pred   AUC(prev wk)  action")
    for week in range(1, weeks + 1):
        champion = reg.production()
        model = reg.load(champion)
        batch = make_rows(BATCH, week=week, seed=seed)
        pred = model.predict_proba(batch)
        served[week] = {"rows": batch, "pred": pred, "model": champion}
        d = drift_report(reference["rows"], batch, reference["pred"], pred)

        actions = []
        perf = None
        if week - 1 >= 1:                                  # last week's labels have arrived
            prev = served[week - 1]
            y = [r["churned"] for r in prev["rows"]]
            perf = round(auc(y, prev["pred"]), 4)
            if prev["model"] != champion:                  # those predictions came from the model we replaced
                actions.append(f"last week was served by v{prev['model']}; judging v{champion} from next week")
                perf_for_trigger = None
            else:
                perf_for_trigger = perf
        else:
            perf_for_trigger = None

        alerts = [f for f in ("monthly_charges", "support_calls", "contract") if d[f] > ALERT]
        if alerts and (perf_for_trigger is None or perf_for_trigger >= reference["auc"] - PERF_DROP):
            actions.append(f"data drift on {', '.join(alerts)}; performance holding, no retrain")

        if perf_for_trigger is not None and perf_for_trigger < reference["auc"] - PERF_DROP:
            drop = reference["auc"] - perf_for_trigger
            if not retrain:
                actions.append(f"AUC down {drop:.3f}; retraining disabled")
            else:
                # train on the newest labels: 70% of last week + all of the week before
                train_new, holdout = _split(served[week - 1]["rows"], 0.7, seed + week)
                train_new += served[week - 2]["rows"] if week - 2 >= 1 else []
                challenger = ChurnModel().fit(train_new)
                ch, cm = _evaluate(challenger, holdout), _evaluate(model, holdout)
                cv = reg.register(challenger, ch, {"trained_week": week, "train_rows": len(train_new),
                                                   "data": fingerprint(train_new), "beat": {"champion": champion, **cm}})
                passed = ch["auc"] >= cm["auc"] + PROMOTE_MARGIN and ch["brier"] <= cm["brier"]
                verdict = (f"challenger v{cv} AUC {ch['auc']} vs champion v{champion} {cm['auc']} on fresh holdout, "
                           f"Brier {ch['brier']} vs {cm['brier']}")
                if passed:
                    reg.set_stage(cv, "production", verdict, week)
                    reference = {"rows": train_new, "pred": challenger.predict_proba(train_new), "auc": ch["auc"]}
                    actions.append(f"AUC down {drop:.3f} -> retrained v{cv}, PROMOTED ({ch['auc']} vs {cm['auc']})")
                else:
                    reg.set_stage(cv, "rejected", verdict, week)
                    actions.append(f"AUC down {drop:.3f} -> retrained v{cv}, REJECTED ({ch['auc']} vs {cm['auc']})")

        row = {"week": week, "model": champion, "psi": d, "auc_prev_week": perf, "actions": actions}
        timeline.append(row)
        log(f"{week:>4}  v{champion:<5} {d['monthly_charges']:>6.3f} {level(d['monthly_charges']):<5} "
            f"{d['support_calls']:>6.3f}   {d['contract']:>8.3f}    {d['prediction']:>6.3f}   "
            f"{'-' if perf is None else f'{perf:.3f}':>9}     {'; '.join(actions) or 'ok'}")

    return {"timeline": timeline, "registry": reg.index}
