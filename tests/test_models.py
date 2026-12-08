import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_cost_router import ComplexityTier, Model, default_registry


class TestModelCatalog(unittest.TestCase):
    def test_default_catalog_covers_all_tiers(self) -> None:
        tiers = {model.tier for model in default_registry().all()}
        self.assertEqual(tiers, {1, 2, 3, 4, 5})

    def test_estimate_cost_math(self) -> None:
        model = Model(
            name="m",
            provider="test",
            input_price_per_1k=0.002,
            output_price_per_1k=0.006,
            context_limit=10_000,
            tier=2,
        )
        self.assertAlmostEqual(model.estimate_cost(2_500, 500), 0.008, places=9)
        self.assertEqual(model.estimate_cost(0, 0), 0.0)

    def test_negative_price_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Model(
                name="bad",
                provider="test",
                input_price_per_1k=-0.1,
                output_price_per_1k=0.1,
                context_limit=1_000,
                tier=1,
            )

    def test_context_fit_boundary(self) -> None:
        model = default_registry().get("swift-7b")
        self.assertTrue(model.fits_context(32_000, 768))
        self.assertFalse(model.fits_context(32_000, 769))

    def test_tier_names(self) -> None:
        self.assertEqual(ComplexityTier.name(1), "trivial")
        self.assertEqual(ComplexityTier.name(5), "expert")
        with self.assertRaises(ValueError):
            ComplexityTier.name(0)


if __name__ == "__main__":
    unittest.main()
