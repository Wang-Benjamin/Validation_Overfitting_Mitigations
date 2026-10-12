"""Accuracy, false acceptance rate and the validation-test gain gap."""

from __future__ import annotations

import unittest


from validation_overfitting.evaluation.metrics import accuracy, false_acceptance_rate, validation_test_gain_gap


class MetricsTests(unittest.TestCase):
    def test_accuracy_and_far_have_explicit_empty_values(self) -> None:
        self.assertIsNone(accuracy([]))
        self.assertEqual(accuracy([True, False, 1, 0]), 0.5)
        with self.assertRaises(ValueError):
            accuracy([True, None])

        empty = false_acceptance_rate([])
        self.assertEqual(empty.to_dict(), {"numerator": 0, "denominator": 0, "rate": None})
        result = false_acceptance_rate(
            [
                {"accepted": False, "test_delta": -0.1},
                {"accepted": True, "test_delta": 0.0},
                {"accepted": True, "test_delta": -0.1},
                {"accepted": True, "test_delta": 0.1},
            ]
        )
        self.assertEqual(result.to_dict(), {"numerator": 2, "denominator": 3, "rate": 2 / 3})
        with self.assertRaises(ValueError):
            false_acceptance_rate([{"accepted": True}])

    def test_gap_is_relative_to_each_runs_own_baseline(self) -> None:
        self.assertAlmostEqual(validation_test_gain_gap(0.7, 0.5, 0.4, 0.4), 0.2)


if __name__ == "__main__":
    unittest.main()
