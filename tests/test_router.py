import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_cost_router import (
    BudgetExceededError,
    ComplexityTier,
    Model,
    ModelRegistry,
    NoQualifiedModelError,
    Router,
    RoutingRequest,
    UnknownModelError,
    default_registry,
)


def make_router() -> Router:
    return Router(default_registry())


class TestRoutingSelection(unittest.TestCase):
    def test_picks_cheapest_qualified_model(self) -> None:
        router = make_router()
        decision = router.route(
            RoutingRequest(
                complexity=ComplexityTier.MODERATE,
                input_tokens=2_000,
                expected_output_tokens=500,
            )
        )
        # balance-pro is the cheapest tier>=3 model in the sample catalog.
        self.assertEqual(decision.model_name, "balance-pro")
        self.assertAlmostEqual(decision.estimated_cost_usd, 0.004, places=9)

    def test_complexity_excludes_under_tiered_models(self) -> None:
        router = make_router()
        decision = router.route(
            RoutingRequest(
                complexity=ComplexityTier.EXPERT,
                input_tokens=1_000,
                expected_output_tokens=1_000,
            )
        )
        self.assertEqual(decision.model_name, "frontier-ultra")

    def test_trivial_task_uses_cheapest_model(self) -> None:
        router = make_router()
        decision = router.route(
            RoutingRequest(
                complexity=ComplexityTier.TRIVIAL,
                input_tokens=1_000,
                expected_output_tokens=1_000,
            )
        )
        self.assertEqual(decision.model_name, "eco-mini")

    def test_context_limit_excludes_small_models(self) -> None:
        router = make_router()
        # 40k tokens exceed swift-7b's 32,768 context; tier-2 work must
        # move up to balance-pro even though swift-7b is cheaper.
        decision = router.route(
            RoutingRequest(
                complexity=ComplexityTier.SIMPLE,
                input_tokens=39_000,
                expected_output_tokens=1_000,
            )
        )
        self.assertEqual(decision.model_name, "balance-pro")

    def test_no_qualified_model_raises(self) -> None:
        router = make_router()
        with self.assertRaises(NoQualifiedModelError):
            router.route(
                RoutingRequest(
                    complexity=ComplexityTier.EXPERT,
                    input_tokens=500_000,
                    expected_output_tokens=1_000,
                )
            )

    def test_input_text_is_estimated(self) -> None:
        router = make_router()
        decision = router.route(
            RoutingRequest(
                complexity=ComplexityTier.SIMPLE,
                input_text="Write a haiku about autumn leaves falling.",
                expected_output_tokens=100,
            )
        )
        self.assertGreater(decision.input_tokens, 0)
        self.assertEqual(decision.model_name, "swift-7b")

    def test_invalid_complexity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RoutingRequest(complexity=9, input_tokens=10)


class TestBudgetHandling(unittest.TestCase):
    def test_over_budget_rejected_by_default(self) -> None:
        router = make_router()
        with self.assertRaises(BudgetExceededError):
            router.route(
                RoutingRequest(
                    complexity=ComplexityTier.EXPERT,
                    input_tokens=6_000,
                    expected_output_tokens=1_500,
                    budget_usd=0.01,
                )
            )

    def test_budget_exactly_at_cost_is_allowed(self) -> None:
        router = make_router()
        decision = router.route(
            RoutingRequest(
                complexity=ComplexityTier.MODERATE,
                input_tokens=2_000,
                expected_output_tokens=500,
                budget_usd=0.004,
            )
        )
        self.assertEqual(decision.model_name, "balance-pro")

    def test_downgrade_when_allowed(self) -> None:
        router = make_router()
        decision = router.route(
            RoutingRequest(
                complexity=ComplexityTier.EXPERT,
                input_tokens=6_000,
                expected_output_tokens=1_500,
                budget_usd=0.06,
                allow_downgrade=True,
            )
        )
        # frontier-ultra costs $0.1575; one tier down, reason-max
        # costs $0.0525 and fits the $0.06 cap.
        self.assertEqual(decision.model_name, "reason-max")
        self.assertTrue(decision.downgraded)

    def test_downgrade_still_rejected_when_nothing_fits(self) -> None:
        router = make_router()
        with self.assertRaises(BudgetExceededError):
            router.route(
                RoutingRequest(
                    complexity=ComplexityTier.EXPERT,
                    input_tokens=6_000,
                    expected_output_tokens=1_500,
                    budget_usd=0.001,
                    allow_downgrade=True,
                )
            )

    def test_preferred_over_budget_falls_back(self) -> None:
        router = make_router()
        decision = router.route(
            RoutingRequest(
                complexity=ComplexityTier.MODERATE,
                input_tokens=2_000,
                expected_output_tokens=500,
                budget_usd=0.005,
                preferred_model="frontier-ultra",
            )
        )
        self.assertEqual(decision.model_name, "balance-pro")


class TestFallbackChain(unittest.TestCase):
    def test_chain_is_cheapest_first(self) -> None:
        router = make_router()
        chain = router.build_fallback_chain(
            RoutingRequest(
                complexity=ComplexityTier.MODERATE,
                input_tokens=1_000,
                expected_output_tokens=1_000,
            )
        )
        self.assertEqual(chain, ["balance-pro", "reason-max", "frontier-ultra"])

    def test_preferred_heads_the_chain(self) -> None:
        router = make_router()
        chain = router.build_fallback_chain(
            RoutingRequest(
                complexity=ComplexityTier.MODERATE,
                input_tokens=1_000,
                expected_output_tokens=1_000,
                preferred_model="reason-max",
            )
        )
        self.assertEqual(chain, ["reason-max", "balance-pro", "frontier-ultra"])

    def test_unavailable_model_is_skipped_in_order(self) -> None:
        router = make_router()
        request = RoutingRequest(
            complexity=ComplexityTier.MODERATE,
            input_tokens=1_000,
            expected_output_tokens=1_000,
            preferred_model="balance-pro",
        )
        decision = router.route(
            request, unavailable=frozenset({"balance-pro", "reason-max"})
        )
        self.assertEqual(decision.model_name, "frontier-ultra")
        self.assertEqual(
            decision.fallback_chain, ["frontier-ultra"]
        )

    def test_unavailable_model_excluded_from_chain(self) -> None:
        router = make_router()
        chain = router.build_fallback_chain(
            RoutingRequest(
                complexity=ComplexityTier.MODERATE,
                input_tokens=1_000,
                expected_output_tokens=1_000,
            ),
            unavailable=frozenset({"balance-pro"}),
        )
        self.assertEqual(chain, ["reason-max", "frontier-ultra"])

    def test_all_unavailable_raises(self) -> None:
        router = make_router()
        with self.assertRaises(NoQualifiedModelError):
            router.route(
                RoutingRequest(
                    complexity=ComplexityTier.EXPERT,
                    input_tokens=100,
                    expected_output_tokens=100,
                ),
                unavailable=frozenset({"frontier-ultra"}),
            )


class TestUnknownModel(unittest.TestCase):
    def test_unknown_preferred_model_raises(self) -> None:
        router = make_router()
        with self.assertRaises(UnknownModelError):
            router.route(
                RoutingRequest(
                    complexity=ComplexityTier.SIMPLE,
                    input_tokens=100,
                    preferred_model="does-not-exist",
                )
            )

    def test_registry_get_unknown_raises(self) -> None:
        registry = default_registry()
        with self.assertRaises(UnknownModelError):
            registry.get("nope")

    def test_duplicate_model_rejected(self) -> None:
        registry = ModelRegistry()
        model = Model(
            name="m1",
            provider="test",
            input_price_per_1k=0.001,
            output_price_per_1k=0.002,
            context_limit=1_000,
            tier=1,
        )
        registry.add(model)
        with self.assertRaises(ValueError):
            registry.add(model)


if __name__ == "__main__":
    unittest.main()
