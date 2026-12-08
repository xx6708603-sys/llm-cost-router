"""Cost-aware routing with budget caps and ordered fallback."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import ComplexityTier, Model, ModelRegistry, UnknownModelError
from .tokens import estimate_tokens


class RoutingError(Exception):
    """Base class for routing failures."""


class NoQualifiedModelError(RoutingError):
    """No available model satisfies complexity and context requirements."""


class BudgetExceededError(RoutingError):
    """Every qualified model costs more than the request budget allows."""


@dataclass(frozen=True)
class RoutingRequest:
    """One unit of work to route.

    Provide either ``input_tokens`` directly or ``input_text`` (which
    is run through the token estimator). ``budget_usd`` caps the
    estimated cost of this single request; ``None`` means no cap.
    ``allow_downgrade`` permits falling back to a model one tier below
    the requested complexity when nothing qualified fits the budget.
    """

    complexity: int
    input_tokens: int | None = None
    input_text: str | None = None
    expected_output_tokens: int = 0
    budget_usd: float | None = None
    preferred_model: str | None = None
    allow_downgrade: bool = False

    def resolved_input_tokens(self) -> int:
        if self.input_tokens is not None:
            if self.input_tokens < 0:
                raise ValueError("input_tokens must be >= 0")
            return self.input_tokens
        if self.input_text is not None:
            return estimate_tokens(self.input_text)
        raise ValueError("provide either input_tokens or input_text")

    def __post_init__(self) -> None:
        ComplexityTier.validate(self.complexity)
        if self.expected_output_tokens < 0:
            raise ValueError("expected_output_tokens must be >= 0")
        if self.budget_usd is not None and self.budget_usd < 0:
            raise ValueError("budget_usd must be >= 0 or None")


@dataclass(frozen=True)
class RoutingDecision:
    """The outcome of a successful routing call."""

    model: Model
    estimated_cost_usd: float
    input_tokens: int
    expected_output_tokens: int
    fallback_chain: list[str]
    downgraded: bool = False
    attempts: list[str] = field(default_factory=list)

    @property
    def model_name(self) -> str:
        return self.model.name


class Router:
    """Pick the cheapest model that can do the job within budget."""

    def __init__(self, registry: ModelRegistry) -> None:
        if len(registry) == 0:
            raise ValueError("registry must contain at least one model")
        self.registry = registry

    # -- candidate selection -------------------------------------------------

    def _candidates(
        self,
        request: RoutingRequest,
        input_tokens: int,
        min_tier: int,
        unavailable: frozenset[str],
    ) -> list[Model]:
        """Available models meeting tier/context, cheapest first.

        Ties break toward the lower tier (least over-qualified), then
        by name, so ordering is fully deterministic.
        """
        output_tokens = request.expected_output_tokens
        qualified = [
            model
            for model in self.registry.all()
            if model.available
            and model.name not in unavailable
            and model.tier >= min_tier
            and model.fits_context(input_tokens, output_tokens)
        ]
        qualified.sort(
            key=lambda m: (
                m.estimate_cost(input_tokens, output_tokens),
                m.tier,
                m.name,
            )
        )
        return qualified

    def _within_budget(
        self, candidates: list[Model], request: RoutingRequest, input_tokens: int
    ) -> list[Model]:
        if request.budget_usd is None:
            return candidates
        return [
            model
            for model in candidates
            if model.estimate_cost(input_tokens, request.expected_output_tokens)
            <= request.budget_usd
        ]

    def build_fallback_chain(
        self,
        request: RoutingRequest,
        unavailable: frozenset[str] = frozenset(),
    ) -> list[str]:
        """Return qualified model names in the order they would be tried.

        The preferred model, when it is qualified and within budget,
        heads the chain; the rest follow cheapest-first. Models that
        are unavailable, under-tiered, over context, or over budget
        are excluded.
        """
        input_tokens = request.resolved_input_tokens()
        candidates = self._within_budget(
            self._candidates(request, input_tokens, request.complexity, unavailable),
            request,
            input_tokens,
        )
        chain = [model.name for model in candidates]
        if request.preferred_model is not None:
            preferred = self.registry.get(request.preferred_model)
            if preferred.name in chain:
                chain.remove(preferred.name)
                chain.insert(0, preferred.name)
        return chain

    # -- routing -------------------------------------------------------------

    def route(
        self,
        request: RoutingRequest,
        unavailable: frozenset[str] = frozenset(),
    ) -> RoutingDecision:
        """Route ``request`` to a single model.

        Selection order:
            1. The preferred model, if it is available, qualified,
               fits the context, and is within budget.
            2. Otherwise the cheapest qualified model within budget.
            3. If nothing qualified fits the budget and downgrading
               is allowed, the cheapest model one tier below the
               requested complexity that fits the budget.

        ``unavailable`` names models to skip (e.g. after a provider
        error); the next model in the fallback chain takes over.

        Raises:
            UnknownModelError: ``preferred_model`` is not registered.
            NoQualifiedModelError: nothing meets tier/context needs.
            BudgetExceededError: qualified models exist but all cost
                more than ``budget_usd`` (and no downgrade applies).
        """
        input_tokens = request.resolved_input_tokens()
        output_tokens = request.expected_output_tokens
        attempts: list[str] = []

        if request.preferred_model is not None:
            preferred = self.registry.get(request.preferred_model)
            attempts.append(preferred.name)
            if (
                preferred.available
                and preferred.name not in unavailable
                and preferred.qualifies_for(request.complexity)
                and preferred.fits_context(input_tokens, output_tokens)
                and (
                    request.budget_usd is None
                    or preferred.estimate_cost(input_tokens, output_tokens)
                    <= request.budget_usd
                )
            ):
                return RoutingDecision(
                    model=preferred,
                    estimated_cost_usd=preferred.estimate_cost(
                        input_tokens, output_tokens
                    ),
                    input_tokens=input_tokens,
                    expected_output_tokens=output_tokens,
                    fallback_chain=self.build_fallback_chain(request, unavailable),
                    attempts=attempts,
                )

        candidates = self._candidates(
            request, input_tokens, request.complexity, unavailable
        )
        if not candidates:
            raise NoQualifiedModelError(
                f"no available model handles complexity "
                f"{request.complexity} ({ComplexityTier.name(request.complexity)}) "
                f"with {input_tokens + output_tokens} tokens of context"
            )

        affordable = self._within_budget(candidates, request, input_tokens)
        if affordable:
            chosen = affordable[0]
            if chosen.name not in attempts:
                attempts.append(chosen.name)
            return RoutingDecision(
                model=chosen,
                estimated_cost_usd=chosen.estimate_cost(input_tokens, output_tokens),
                input_tokens=input_tokens,
                expected_output_tokens=output_tokens,
                fallback_chain=self.build_fallback_chain(request, unavailable),
                attempts=attempts,
            )

        cheapest = candidates[0]
        cheapest_cost = cheapest.estimate_cost(input_tokens, output_tokens)
        if request.allow_downgrade and request.complexity > ComplexityTier.TRIVIAL:
            downgraded_pool = self._within_budget(
                self._candidates(
                    request, input_tokens, request.complexity - 1, unavailable
                ),
                request,
                input_tokens,
            )
            # Only genuinely lower-tier models count as a downgrade;
            # qualified ones were already priced out above.
            downgraded_pool = [
                m for m in downgraded_pool if m.tier < request.complexity
            ]
            if downgraded_pool:
                chosen = downgraded_pool[0]
                attempts.append(chosen.name)
                return RoutingDecision(
                    model=chosen,
                    estimated_cost_usd=chosen.estimate_cost(
                        input_tokens, output_tokens
                    ),
                    input_tokens=input_tokens,
                    expected_output_tokens=output_tokens,
                    fallback_chain=[m.name for m in downgraded_pool],
                    downgraded=True,
                    attempts=attempts,
                )

        raise BudgetExceededError(
            f"cheapest qualified model {cheapest.name!r} costs "
            f"${cheapest_cost:.6f}, over the ${request.budget_usd:.6f} budget"
        )
