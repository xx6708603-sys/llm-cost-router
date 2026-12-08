import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_cost_router import CostTracker, UnknownModelError, default_registry


class TestCostTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = CostTracker(default_registry())

    def test_total_cost_accumulates(self) -> None:
        self.tracker.record("balance-pro", 2_000, 500, task="summary")
        self.tracker.record("eco-mini", 1_000, 1_000, task="tagging")
        # balance-pro: 2*0.001 + 0.5*0.004 = 0.004
        # eco-mini:    1*0.00015 + 1*0.0006 = 0.00075
        self.assertAlmostEqual(self.tracker.total_cost_usd(), 0.00475, places=9)
        self.assertEqual(self.tracker.request_count(), 2)
        self.assertEqual(self.tracker.total_input_tokens(), 3_000)
        self.assertEqual(self.tracker.total_output_tokens(), 1_500)

    def test_cost_by_model_aggregates(self) -> None:
        self.tracker.record("balance-pro", 2_000, 500, task="summary")
        self.tracker.record("balance-pro", 1_000, 0, task="summary")
        self.tracker.record("eco-mini", 1_000, 1_000, task="tagging")
        by_model = self.tracker.cost_by_model()
        self.assertAlmostEqual(by_model["balance-pro"], 0.005, places=9)
        self.assertAlmostEqual(by_model["eco-mini"], 0.00075, places=9)
        self.assertEqual(
            self.tracker.requests_by_model(),
            {"balance-pro": 2, "eco-mini": 1},
        )

    def test_cost_by_task_aggregates(self) -> None:
        self.tracker.record("balance-pro", 2_000, 500, task="summary")
        self.tracker.record("reason-max", 1_000, 1_000, task="summary")
        self.tracker.record("eco-mini", 1_000, 1_000, task="tagging")
        by_task = self.tracker.cost_by_task()
        # summary: 0.004 + (0.005 + 0.015) = 0.024
        self.assertAlmostEqual(by_task["summary"], 0.024, places=9)
        self.assertAlmostEqual(by_task["tagging"], 0.00075, places=9)
        self.assertAlmostEqual(
            sum(by_task.values()), self.tracker.total_cost_usd(), places=9
        )

    def test_unknown_model_record_raises(self) -> None:
        with self.assertRaises(UnknownModelError):
            self.tracker.record("ghost-model", 100, 100)

    def test_negative_tokens_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.record("eco-mini", -1, 0)

    def test_budget_alert_fires_once_per_threshold(self) -> None:
        self.tracker.set_budget(0.01, thresholds=(0.5, 1.0))
        # First record: $0.004 -> below the 50% line, no alert.
        self.assertIsNone(self.tracker.record("balance-pro", 2_000, 500))
        # Second: +$0.004 = $0.008 -> crosses 50%, alert fires.
        alert = self.tracker.record("balance-pro", 2_000, 500)
        self.assertIsNotNone(alert)
        self.assertEqual(alert.threshold_fraction, 0.5)
        # Third: +$0.004 = $0.012 -> crosses 100%, next alert fires.
        alert = self.tracker.record("balance-pro", 2_000, 500)
        self.assertIsNotNone(alert)
        self.assertEqual(alert.threshold_fraction, 1.0)
        # Fourth: thresholds already fired, no repeat alerts.
        self.assertIsNone(self.tracker.record("balance-pro", 2_000, 500))

    def test_remaining_budget(self) -> None:
        self.assertIsNone(self.tracker.remaining_budget_usd())
        self.tracker.set_budget(0.01)
        self.tracker.record("balance-pro", 2_000, 500)
        self.assertAlmostEqual(self.tracker.remaining_budget_usd(), 0.006, places=9)

    def test_invalid_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.tracker.set_budget(0)
        with self.assertRaises(ValueError):
            self.tracker.set_budget(1.0, thresholds=(1.5,))

    def test_summary_shape(self) -> None:
        self.tracker.set_budget(1.0)
        self.tracker.record("eco-mini", 1_000, 1_000, task="tagging")
        summary = self.tracker.summary()
        self.assertEqual(summary["requests"], 1)
        self.assertAlmostEqual(summary["total_cost_usd"], 0.00075, places=9)
        self.assertEqual(summary["cost_by_model"], {"eco-mini": 0.00075})
        self.assertEqual(summary["cost_by_task"], {"tagging": 0.00075})
        self.assertAlmostEqual(summary["remaining_budget_usd"], 0.99925, places=9)


if __name__ == "__main__":
    unittest.main()
