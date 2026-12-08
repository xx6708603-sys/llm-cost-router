"""Model catalog: pricing, context limits, and capability tiers.

Prices are expressed in USD per 1,000 tokens. The bundled sample catalog
uses illustrative prices so the router works out of the box; replace it
with your providers' current prices before relying on it for billing.
"""

from __future__ import annotations

from dataclasses import dataclass


class UnknownModelError(KeyError):
    """Raised when a model name is not present in the registry."""


class ComplexityTier:
    """Task complexity levels, from trivial to expert.

    A model qualifies for a task when ``model.tier >= task_complexity``.
    """

    TRIVIAL = 1
    SIMPLE = 2
    MODERATE = 3
    COMPLEX = 4
    EXPERT = 5

    NAMES = {
        1: "trivial",
        2: "simple",
        3: "moderate",
        4: "complex",
        5: "expert",
    }

    @classmethod
    def validate(cls, tier: int) -> int:
        if not isinstance(tier, int) or isinstance(tier, bool):
            raise ValueError(f"complexity tier must be an int, got {tier!r}")
        if tier < cls.TRIVIAL or tier > cls.EXPERT:
            raise ValueError(
                f"complexity tier must be between {cls.TRIVIAL} and {cls.EXPERT}, got {tier}"
            )
        return tier

    @classmethod
    def name(cls, tier: int) -> str:
        cls.validate(tier)
        return cls.NAMES[tier]


@dataclass(frozen=True)
class Model:
    """One routable model.

    Attributes:
        name: Unique model identifier used for routing and reporting.
        provider: Provider label, informational only.
        input_price_per_1k: USD charged per 1,000 input tokens.
        output_price_per_1k: USD charged per 1,000 output tokens.
        context_limit: Maximum total tokens (input + output) per request.
        tier: Highest task complexity this model is trusted to handle.
        available: Whether the model can currently serve requests.
    """

    name: str
    provider: str
    input_price_per_1k: float
    output_price_per_1k: float
    context_limit: int
    tier: int
    available: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("model name must not be empty")
        if self.input_price_per_1k < 0 or self.output_price_per_1k < 0:
            raise ValueError(f"model {self.name!r} prices must be >= 0")
        if self.context_limit <= 0:
            raise ValueError(f"model {self.name!r} context_limit must be > 0")
        ComplexityTier.validate(self.tier)

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Return the USD cost of a request with the given token counts."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts must be >= 0")
        return (
            input_tokens / 1000.0 * self.input_price_per_1k
            + output_tokens / 1000.0 * self.output_price_per_1k
        )

    def fits_context(self, input_tokens: int, output_tokens: int) -> bool:
        return input_tokens + output_tokens <= self.context_limit

    def qualifies_for(self, complexity: int) -> bool:
        ComplexityTier.validate(complexity)
        return self.tier >= complexity


class ModelRegistry:
    """A name-keyed collection of :class:`Model` entries."""

    def __init__(self, models: list[Model] | None = None) -> None:
        self._models: dict[str, Model] = {}
        for model in models or []:
            self.add(model)

    def add(self, model: Model) -> None:
        if model.name in self._models:
            raise ValueError(f"duplicate model name: {model.name!r}")
        self._models[model.name] = model

    def get(self, name: str) -> Model:
        try:
            return self._models[name]
        except KeyError:
            known = ", ".join(sorted(self._models)) or "<none>"
            raise UnknownModelError(
                f"unknown model {name!r}; registered models: {known}"
            ) from None

    def __contains__(self, name: object) -> bool:
        return name in self._models

    def __len__(self) -> int:
        return len(self._models)

    def all(self) -> list[Model]:
        """Return all models sorted by name for deterministic output."""
        return [self._models[name] for name in sorted(self._models)]

    def names(self) -> list[str]:
        return sorted(self._models)


def default_registry() -> ModelRegistry:
    """Return the bundled sample catalog.

    Prices are illustrative snapshots for demonstration and testing,
    not live provider quotes. Edit them (or build your own registry)
    to match the prices you actually pay.
    """
    return ModelRegistry(
        [
            Model(
                name="eco-mini",
                provider="sample",
                input_price_per_1k=0.00015,
                output_price_per_1k=0.00060,
                context_limit=128_000,
                tier=ComplexityTier.TRIVIAL,
            ),
            Model(
                name="swift-7b",
                provider="sample",
                input_price_per_1k=0.00020,
                output_price_per_1k=0.00080,
                context_limit=32_768,
                tier=ComplexityTier.SIMPLE,
            ),
            Model(
                name="balance-pro",
                provider="sample",
                input_price_per_1k=0.00100,
                output_price_per_1k=0.00400,
                context_limit=128_000,
                tier=ComplexityTier.MODERATE,
            ),
            Model(
                name="reason-max",
                provider="sample",
                input_price_per_1k=0.00500,
                output_price_per_1k=0.01500,
                context_limit=200_000,
                tier=ComplexityTier.COMPLEX,
            ),
            Model(
                name="frontier-ultra",
                provider="sample",
                input_price_per_1k=0.01500,
                output_price_per_1k=0.04500,
                context_limit=200_000,
                tier=ComplexityTier.EXPERT,
            ),
        ]
    )
