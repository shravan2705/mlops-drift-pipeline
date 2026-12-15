import json
import random
import tempfile
import unittest
from pathlib import Path

from mlpipe.data import make_rows
from mlpipe.drift import level, psi_categorical, psi_numeric
from mlpipe.model import ChurnModel, auc, brier
from mlpipe.pipeline import run
from mlpipe.registry import Registry, fingerprint


class DriftTest(unittest.TestCase):
    def test_same_distribution_is_stable(self):
        rng = random.Random(1)
        a = [rng.gauss(0, 1) for _ in range(2000)]
        b = [rng.gauss(0, 1) for _ in range(2000)]
        self.assertEqual(level(psi_numeric(a, b)), "ok")

    def test_shifted_distribution_alerts(self):
        rng = random.Random(2)
        a = [rng.gauss(0, 1) for _ in range(2000)]
        b = [rng.gauss(1.2, 1) for _ in range(2000)]
        self.assertEqual(level(psi_numeric(a, b)), "ALERT")

    def test_categorical_psi(self):
        self.assertLess(psi_categorical(["a"] * 50 + ["b"] * 50, ["a"] * 52 + ["b"] * 48), 0.01)
        self.assertGreater(psi_categorical(["a"] * 90 + ["b"] * 10, ["a"] * 30 + ["b"] * 70), 0.25)


class ModelTest(unittest.TestCase):
    def test_auc_and_brier(self):
        self.assertEqual(auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)   # ties count half
        self.assertEqual(auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)
        self.assertAlmostEqual(brier([1, 0], [0.75, 0.25]), 0.0625)

    def test_model_learns_and_round_trips(self):
        train, test = make_rows(2000, 0, seed=3), make_rows(1000, 1, seed=3)
        m = ChurnModel().fit(train)
        y = [r["churned"] for r in test]
        score = auc(y, m.predict_proba(test))
        self.assertGreater(score, 0.78)
        again = ChurnModel.from_dict(json.loads(json.dumps(m.to_dict())))
        self.assertEqual(again.predict_proba(test[:5]), m.predict_proba(test[:5]))

    def test_data_is_reproducible(self):
        self.assertEqual(fingerprint(make_rows(50, 2, seed=9)), fingerprint(make_rows(50, 2, seed=9)))


class RegistryTest(unittest.TestCase):
    def test_promotion_archives_the_old_champion(self):
        with tempfile.TemporaryDirectory() as d:
            reg = Registry(Path(d))
            m = ChurnModel().fit(make_rows(300, 0, seed=1), epochs=20)
            v1 = reg.register(m, {"auc": 0.8, "brier": 0.1}, {"trained_week": 0})
            reg.set_stage(v1, "production", "first", 0)
            v2 = reg.register(m, {"auc": 0.9, "brier": 0.1}, {"trained_week": 3})
            reg.set_stage(v2, "production", "better", 3)
            again = Registry(Path(d))      # reload from disk
            self.assertEqual(again.production(), 2)
            self.assertEqual(again.index["versions"]["1"]["stage"], "archived")
            self.assertEqual([e["version"] for e in again.index["events"]], [1, 2])


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.on = run(out=Path(cls.tmp, "on"), log=lambda *a, **k: None)
        cls.off = run(retrain=False, out=Path(cls.tmp, "off"), log=lambda *a, **k: None)

    def test_data_drift_alone_does_not_retrain(self):
        week4 = self.on["timeline"][3]
        self.assertGreater(week4["psi"]["monthly_charges"], 0.25)
        self.assertIn("no retrain", week4["actions"][0])
        self.assertEqual(week4["model"], 1)

    def test_concept_drift_triggers_retrain_and_promotion(self):
        week7 = self.on["timeline"][6]
        self.assertIn("PROMOTED", week7["actions"][0])
        self.assertEqual(self.on["registry"]["production"], 2)
        self.assertEqual(self.on["registry"]["versions"]["1"]["stage"], "archived")

    def test_retraining_recovers_performance(self):
        after_on = [w["auc_prev_week"] for w in self.on["timeline"][8:]]
        after_off = [w["auc_prev_week"] for w in self.off["timeline"][8:]]
        self.assertTrue(all(a > b + 0.08 for a, b in zip(after_on, after_off)), (after_on, after_off))

    def test_no_retrain_keeps_v1(self):
        self.assertEqual(self.off["registry"]["production"], 1)
        self.assertEqual(len(self.off["registry"]["versions"]), 1)


if __name__ == "__main__":
    unittest.main()
