# mlops-drift-pipeline — catch model drift, retrain, and promote safely

[![ci](https://github.com/shravan2705/mlops-drift-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/shravan2705/mlops-drift-pipeline/actions/workflows/ci.yml)

A machine learning model is right on the day you ship it. Then the world changes. This repo
runs a churn model through **10 simulated weeks of production** and shows the full MLOps loop:

**train → register → serve → monitor drift → retrain → gate → promote**

It also teaches the difference that trips most teams up:

- **Data drift:** the inputs change (prices go up), but the model still works. Alert, but don't retrain.
- **Concept drift:** the inputs look the same, but what they *mean* changes (a competitor starts
  poaching loyal customers), and the model quietly gets worse. This is what needs retraining.

Everything is the **Python standard library**: the model, the drift statistics, the metrics and
the registry are all short files you can read. Nothing to install, and a full run takes about a second.

<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/flow-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/flow-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/flow-dark.svg">
  <img src="docs/flow-light.svg" width="100%" alt="A production model is monitored for data drift and accuracy. When accuracy drops, a challenger is trained. It must beat the current model at the gate to be promoted. Otherwise the champion stays.">
</picture>

---

## Quick start

You need Python 3.9 or newer.

```bash
git clone https://github.com/shravan2705/mlops-drift-pipeline
cd mlops-drift-pipeline

python3 run_pipeline.py                 # 10 weeks with monitoring and automatic retraining
python3 run_pipeline.py --no-retrain    # same weeks, model never updated
python3 -m unittest discover -s tests -v
```

| Option | Default | What it does |
|---|---|---|
| `--weeks` | 10 | Number of production weeks to simulate |
| `--seed` | 7 | Random seed: same seed, same data, same results |
| `--no-retrain` | off | Monitor only: shows what happens if nobody retrains |
| `--out` | `artifacts` | Where the registry and timeline are written |

## Real output

`python3 run_pipeline.py`:

```text
week 0  trained v1 on 3000 rows (data bbe754e8d975), validation AUC 0.8417, Brier 0.1024 -> production

week  model  PSI charges  PSI calls  PSI contract  PSI pred   AUC(prev wk)  action
   1  v1      0.005 ok     0.002      0.006     0.007           -     ok
   2  v1      0.011 ok     0.003      0.003     0.008       0.808     ok
   3  v1      0.011 ok     0.002      0.001     0.010       0.806     ok
   4  v1      1.316 ALERT  0.004      0.009     0.175       0.816     data drift on monthly_charges; performance holding, no retrain
   5  v1      1.594 ALERT  0.002      0.004     0.205       0.786     data drift on monthly_charges; performance holding, no retrain
   6  v1      1.502 ALERT  0.007      0.002     0.154       0.784     data drift on monthly_charges; performance holding, no retrain
   7  v1      1.438 ALERT  0.006      0.003     0.189       0.616     AUC down 0.226 -> retrained v2, PROMOTED (0.7636 vs 0.6042)
   8  v2      0.024 ok     0.002      0.010     0.019       0.567     last week was served by v1; judging v2 from next week
   9  v2      0.024 ok     0.007      0.000     0.015       0.747     ok
  10  v2      0.022 ok     0.011      0.007     0.012       0.731     ok

Model registry:
  v1   archived    trained week 0, 3000 rows, data bbe754e8d975, AUC 0.8417, Brier 0.1024
  v2   production  trained week 7, 1700 rows, data 2e40bb7e9d78, AUC 0.7636, Brier 0.1768

Serving: v2.  Details in artifacts/registry/ and artifacts/timeline.json
```

Compare the last weeks with `--no-retrain`:

```text
   7  v1      1.438 ALERT  0.006      0.003     0.189       0.616     AUC down 0.226; retraining disabled
   8  v1      1.381 ALERT  0.002      0.008     0.225       0.567     AUC down 0.275; retraining disabled
   9  v1      1.356 ALERT  0.011      0.001     0.141       0.608     AUC down 0.234; retraining disabled
  10  v1      1.374 ALERT  0.010      0.004     0.161       0.591     AUC down 0.251; retraining disabled
```

With retraining, AUC is back to **0.747 / 0.731** in weeks 9–10. Without it, it stays at
**0.608 / 0.591**, barely better than a coin flip at ranking who will leave.

## How to read the run

Model AUC by production week, with and without automatic retraining (seed 7):

<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/results-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/results-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img src="docs/results-light.svg" width="100%" alt="AUC holds near 0.8 until week 5, falls to 0.62 in week 6 and 0.57 in week 7. With retraining it recovers to 0.75 and 0.73. Without it, AUC stays at 0.61 and 0.59.">
</picture>

| Weeks | What happens in the world | What the monitor sees | What the pipeline does |
|---|---|---|---|
| 1–3 | Nothing changes | PSI near 0; AUC 0.81 (normal week-to-week noise) | Nothing. Noise isn't a reason to retrain |
| 4–6 | **Price rise:** monthly charges go up by $25 | PSI on `monthly_charges` jumps to 1.3+ (**ALERT**), but AUC holds at 0.78–0.82 | Raises a data-drift alert and keeps the model. The rules haven't changed, so the model still ranks customers well |
| 6+ | **Competitor offer:** long-time, high-paying customers start leaving | Inputs look no different, **but AUC falls to 0.616** once week 6's labels arrive | Retrains on the newest labels, gates the challenger, promotes v2, and resets the drift baseline |
| 8 | | Last week's predictions came from v1 | Doesn't judge v2 on v1's predictions |
| 9–10 | | AUC 0.73–0.75 with v2 | Steady |

**The lesson:** drift statistics tell you something changed. Only performance on real outcomes
(labels) tells you whether it matters. Labels arrive later (here, one week), so you need both.

## How it works

```
make_rows(week) ──► production model scores the batch ──► drift_report(reference vs batch)
                                     │                               │
                    labels arrive a week later ──► AUC on last week's predictions
                                                                     │
                       AUC dropped more than 0.10 below validation?  │
                                     ▼ yes
             train challenger on the newest labels ──► gate on a fresh holdout ──► promote or reject
                                                                     │
                                                          registry: v1 archived, v2 production
```

### The data (`mlpipe/data.py`)

Synthetic churn data: `tenure_months`, `monthly_charges`, `support_calls`, `contract` →
`churned`. Each week's batch is generated from that week's "rules of the world", so the drift is
real and reproducible with the same seed.

### The model (`mlpipe/model.py`)

Logistic regression with feature scaling and one-hot contract type, trained by gradient descent.
It's about 60 lines. AUC (via ranks) and the Brier score (calibration) are hand-written too.

### Drift (`mlpipe/drift.py`)

**Population Stability Index** per feature and on the model's predictions:

```
PSI = Σ over bins (new% − ref%) × ln(new% / ref%)
      < 0.10 ok      0.10 – 0.25 warn      > 0.25 ALERT
```

Numeric features use 10 quantile bins taken from the reference data. Categorical features use their categories.

### The policy (`mlpipe/pipeline.py`)

| Rule | Value | Why |
|---|---|---|
| Minimum AUC to serve at all | 0.70 | Never ship a model that can't rank |
| Retrain trigger | Live AUC more than **0.10** below the model's validation AUC | Weekly AUC on 1,000 rows moves about ±0.05 from noise alone. A tighter threshold retrains on noise |
| Data drift alone | Alert only | Inputs moving doesn't mean the model is wrong |
| Training data for a retrain | All of the week before last + 70% of last week | Learn the newest behaviour |
| Promotion gate | Challenger AUC ≥ champion AUC **+ 0.01** *and* Brier score no worse, on a fresh holdout neither model trained on | A new model has to prove it's better, not just newer |
| After promotion | Reset the drift reference to the new training data | Measure drift against what the current model learned from |

### The registry (`mlpipe/registry.py`)

```
artifacts/registry/registry.json   every version, its stage, metrics, and an event log
artifacts/registry/v1.json         weights + metadata
artifacts/registry/v2.json
artifacts/timeline.json            week-by-week drift, AUC and actions
```

Every version records the week it was trained, its row count and a **fingerprint of its
training data** (a SHA-256 hash), so you can always answer "what was this model trained on?".
Stages are `production`, `archived` (the old champion) or `rejected` (failed the gate).

## Try this

- **Tighten the trigger:** set `PERF_DROP = 0.03` in `mlpipe/pipeline.py` and rerun. The pipeline
  retrains in weeks 2, 3, 5 and 6 on noise alone, and the gate rejects all four challengers
  (for example 0.8026 vs 0.8161 in week 2), because there was nothing real to learn. Real drift
  in week 7 still gets promoted. The gate is what keeps a twitchy trigger from shipping worse models.
- **Change the seed:** `--seed 11`. The numbers move, but the story holds. The tests check the
  behaviour, not exact numbers.
- **Add a new drift:** edit `regime()` in `mlpipe/data.py`, for example a jump in support calls
  from week 3, and see whether the monitor or the AUC catches it first.

## Tests

11 tests: PSI on stable, shifted and categorical data, AUC and Brier including ties, the model
learning and round-tripping through JSON, the registry archiving the old champion, and the full
pipeline. The pipeline tests check that data drift alone doesn't retrain, that concept drift
triggers a promoted retrain, and that retraining beats not retraining in weeks 9–10 by at least 0.08 AUC.

## Taking this to production

| Here | In production |
|---|---|
| `make_rows()` | Your feature pipeline or feature store |
| Hand-written logistic regression | scikit-learn, XGBoost or PyTorch. The pipeline logic doesn't change |
| `Registry` (JSON files) | MLflow Model Registry, SageMaker Model Registry or Vertex AI Model Registry |
| `drift.py` | Evidently, NannyML or your monitoring stack, with the same PSI thresholds |
| `run_pipeline.py` loop | A scheduled job (Airflow, Argo Workflows or GitHub Actions) on each new batch |
| Auto-promote | Promote to **staging** automatically. Go to production via canary or shadow traffic, with a human sign-off for high-impact models |

## Files

```
mlpipe/data.py        synthetic churn data with data drift (week 4) and concept drift (week 6)
mlpipe/model.py       logistic regression, AUC, Brier score
mlpipe/drift.py       Population Stability Index for numeric and categorical features
mlpipe/registry.py    file-based model registry with stages, lineage and an event log
mlpipe/pipeline.py    the weekly loop: monitor, trigger, retrain, gate, promote
run_pipeline.py       run it
tests/                11 tests
```

## Related

[llm-eval-harness](https://github.com/shravan2705/llm-eval-harness) gates LLM prompt changes the way this gates model changes ·
[llm-guardrails-gateway](https://github.com/shravan2705/llm-guardrails-gateway) ·
[rag-from-scratch](https://github.com/shravan2705/rag-from-scratch)

MIT licensed. All data is synthetic.
