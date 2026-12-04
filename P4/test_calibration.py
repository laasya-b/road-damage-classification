"""Numerical and policy checks; run from the repository root."""
import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from .calibration import (CLASSES, apply_triage, classification_metrics, fit_temperature,
                              nll, probabilities, read_logits_csv, select_threshold)
except ImportError:
    from calibration import (CLASSES, apply_triage, classification_metrics, fit_temperature,
                             nll, probabilities, read_logits_csv, select_threshold)


class CalibrationTests(unittest.TestCase):
    def test_temperature_recovers_known_probability(self):
        # 80% class-0 observations, with raw scores encoding 16:1 odds.
        logits = np.tile([math.log(16), 0, -1000, -1000], (100, 1))
        labels = np.array([0] * 80 + [1] * 20)
        temperature = fit_temperature(logits, labels)
        self.assertAlmostEqual(temperature, 2.0, places=5)
        self.assertLess(nll(logits, labels, temperature), nll(logits, labels))

    def test_scaling_preserves_predictions_and_normalizes_extreme_scores(self):
        logits = np.array([[10000.0, 9999, -10000, 0], [-5, -4, -3, -2]])
        for temperature in (0.01, 1.0, 10.0, 100.0):
            p = probabilities(logits, temperature)
            np.testing.assert_allclose(p.sum(axis=1), 1)
            np.testing.assert_array_equal(p.argmax(axis=1), logits.argmax(axis=1))

    def test_threshold_keeps_ties_together(self):
        confidence = np.array([0.9, 0.8, 0.8, 0.6])
        correct = np.array([True, True, False, False])
        threshold, status, _ = select_threshold(confidence, correct, 0.9, 1)
        self.assertEqual(threshold, 0.9)
        self.assertEqual(status, "target_met")
        # Cannot accept only the correct member of the two-way .8 tie.
        self.assertEqual(int((confidence >= threshold).sum()), 1)

    def test_maximum_feasible_coverage_not_first_feasible_threshold(self):
        confidence = np.array([0.99, 0.9, 0.8, 0.7, 0.6])
        correct = np.array([True, False, True, True, False])
        threshold, _, _ = select_threshold(confidence, correct, 0.75, 1)
        self.assertEqual(threshold, 0.7)

    def test_infeasible_policy_routes_everything_to_review(self):
        logits = np.array([[1000.0, 0, 0, 0]])
        conf = probabilities(logits).max(axis=1)
        threshold, status, _ = select_threshold(conf, np.array([False]), 0.9, 1)
        self.assertEqual(status, "all_review_no_feasible_threshold")
        self.assertTrue(apply_triage(logits, 1.0, threshold)[3].all())

    def test_known_metrics(self):
        # Uniform predictions give NLL log(4), ECE .75 if every label is D00.
        metrics = classification_metrics(np.zeros((8, 4)), np.zeros(8, dtype=int))
        self.assertAlmostEqual(metrics["nll"], math.log(4))
        self.assertAlmostEqual(metrics["ece_15"], 0.75)
        self.assertAlmostEqual(metrics["brier_multiclass"], 0.75)

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            probabilities(np.ones((2, 4)), 0)
        with self.assertRaises(ValueError):
            probabilities(np.array([[float("nan"), 0, 0, 0]]))
        with self.assertRaises(ValueError):
            select_threshold(np.array([0.9]), np.array([True]), 1.1, 1)

    def test_csv_class_order_and_prediction_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            fields = ["path", "label", *[f"logit_{c}" for c in CLASSES], "pred"]
            row = dict(path="a.jpg", label="D40", logit_D00=0, logit_D10=0,
                       logit_D20=0, logit_D40=3, pred="D40")
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
            _, _, labels = read_logits_csv(path)
            self.assertEqual(labels.tolist(), [3])
            row["pred"] = "D00"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaises(ValueError):
                read_logits_csv(path)


if __name__ == "__main__":
    unittest.main()
