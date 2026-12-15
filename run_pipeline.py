"""Run 10 weeks of production with drift, monitoring and automatic retraining.

    python run_pipeline.py                 # with retraining
    python run_pipeline.py --no-retrain    # same weeks, model never updated: compare the AUC
"""
import argparse
import json
from pathlib import Path

from mlpipe.pipeline import run

p = argparse.ArgumentParser()
p.add_argument("--weeks", type=int, default=10)
p.add_argument("--seed", type=int, default=7)
p.add_argument("--no-retrain", action="store_true")
p.add_argument("--out", default="artifacts")
a = p.parse_args()

result = run(a.weeks, a.seed, retrain=not a.no_retrain, out=Path(a.out))
Path(a.out, "timeline.json").write_text(json.dumps(result["timeline"], indent=2))

print("\nModel registry:")
for v, info in result["registry"]["versions"].items():
    m = info["metrics"]
    print(f"  v{v:<3} {info['stage']:<11} trained week {info['trained_week']}, {info['train_rows']} rows, "
          f"data {info['data']}, AUC {m['auc']}, Brier {m['brier']}")
print(f"\nServing: v{result['registry']['production']}.  Details in {a.out}/registry/ and {a.out}/timeline.json")
