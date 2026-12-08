"""llm-cost-router: route LLM requests to the cheapest capable model.

Zero-dependency toolkit for cost-aware model selection:

- a model catalog with per-1K-token prices, context limits, and
  capability tiers (:mod:`llm_cost_router.models`);
- routing by task complexity and per-request budget, with an ordered
  fallback chain (:mod:`llm_cost_router.router`);
- character-level token estimation for mixed Chinese/English text
  (:mod:`llm_cost_router.tokens`);
- cumulative cost tracking with per-model/per-task aggregates and
  budget alerts (:mod:`llm_cost_router.stats`).
"""

from .models import (
    ComplexityTier,
    Model,
    ModelRegistry,
    UnknownModelError,
    default_registry,
)
from .router import (
    BudgetExceededError,
    NoQualifiedModelError,
    Router,
    RoutingDecision,
    RoutingError,
    RoutingRequest,
)
from .stats import BudgetAlert, CostTracker, UsageRecord
from .tokens import (
    TokenEstimate,
    estimate_messages_tokens,
    estimate_tokens,
    estimate_tokens_detailed,
)

__version__ = "0.1.0"

__all__ = [
    "BudgetAlert",
    "BudgetExceededError",
    "ComplexityTier",
    "CostTracker",
    "Model",
    "ModelRegistry",
    "NoQualifiedModelError",
    "Router",
    "RoutingDecision",
    "RoutingError",
    "RoutingRequest",
    "TokenEstimate",
    "UnknownModelError",
    "UsageRecord",
    "__version__",
    "default_registry",
    "estimate_messages_tokens",
    "estimate_tokens",
    "estimate_tokens_detailed",
]
