"""Cumulative cost tracking, aggregation, and budget alerts."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import ModelRegistry


@dataclass(frozen=True)
class UsageRecord:
    """One completed (or billed) request."""

    model_name: str
    task: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


@dataclass(frozen=True)
class BudgetAlert:
    """Fired when cumulative spend crosses a configured threshold."""

    threshold_fraction: float
    budget_usd: float
    spent_usd: float

    @property
    def message(self) -> str:
        return (
            f"budget alert: spent ${self.spent_usd:.6f} of "
            f"${self.budget_usd:.6f} "
            f"({self.spent_usd / self.budget_usd:.1%}), "
            f"crossed the {self.threshold_fraction:.0%} threshold"
        )


@dataclass
class CostTracker:
    """Accumulate usage and aggregate it by model and by task.

    Set a total budget with :meth:`set_budget`; :meth:`record` then
    returns a :class:`BudgetAlert` the first time each threshold is
    crossed, and ``None`` otherwise. Each threshold fires at most
    once per budget.
    """

    registry: ModelRegistry
    records: list[UsageRecord] = field(default_factory=list)
    _budget_usd: float | None = None
    _thresholds: tuple[float, ...] = (0.8, 1.0)
    _fired_thresholds: set[float] = field(default_factory=set)

    def set_budget(
        self, budget_usd: float, thresholds: tuple[float, ...] = (0.8, 1.0)
    ) -> None:
        if budget_usd <= 0:
            raise ValueError("budget_usd must be > 0")
        for threshold in thresholds:
            if not 0 < threshold <= 1.0:
                raise ValueError("thresholds must be fractions in (0, 1]")
        self._budget_usd = budget_usd
        self._thresholds = tuple(sorted(thresholds))
        self._fired_thresholds = set()

    def record(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        task: str = "default",
    ) -> BudgetAlert | None:
        """Record one request's usage; return an alert if one fires.

        Raises:
            UnknownModelError: ``model_name`` is not in the registry.
        """
        model = self.registry.get(model_name)
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts must be >= 0")
        self.records.append(
            UsageRecord(
                model_name=model_name,
                task=task,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=model.estimate_cost(input_tokens, output_tokens),
            )
        )
        return self._check_alerts()

    def _check_alerts(self) -> BudgetAlert | None:
        if self._budget_usd is None:
            return None
        spent = self.total_cost_usd()
        for threshold in self._thresholds:
            if threshold in self._fired_thresholds:
                continue
            if spent >= threshold * self._budget_usd:
                self._fired_thresholds.add(threshold)
                return BudgetAlert(
                    threshold_fraction=threshold,
                    budget_usd=self._budget_usd,
                    spent_usd=spent,
                )
        return None

    # -- aggregates ----------------------------------------------------------

    def total_cost_usd(self) -> float:
        return sum(record.cost_usd for record in self.records)

    def total_input_tokens(self) -> int:
        return sum(record.input_tokens for record in self.records)

    def total_output_tokens(self) -> int:
        return sum(record.output_tokens for record in self.records)

    def request_count(self) -> int:
        return len(self.records)

    def cost_by_model(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for record in self.records:
            totals[record.model_name] = (
                totals.get(record.model_name, 0.0) + record.cost_usd
            )
        return dict(sorted(totals.items()))

    def cost_by_task(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for record in self.records:
            totals[record.task] = totals.get(record.task, 0.0) + record.cost_usd
        return dict(sorted(totals.items()))

    def requests_by_model(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.records:
            counts[record.model_name] = counts.get(record.model_name, 0) + 1
        return dict(sorted(counts.items()))

    def remaining_budget_usd(self) -> float | None:
        """Budget left, or ``None`` when no budget is set. May go negative."""
        if self._budget_usd is None:
            return None
        return self._budget_usd - self.total_cost_usd()

    def summary(self) -> dict:
        """Return a JSON-friendly snapshot of all aggregates."""
        return {
            "requests": self.request_count(),
            "total_cost_usd": round(self.total_cost_usd(), 6),
            "total_input_tokens": self.total_input_tokens(),
            "total_output_tokens": self.total_output_tokens(),
            "cost_by_model": {
                name: round(cost, 6) for name, cost in self.cost_by_model().items()
            },
            "cost_by_task": {
                name: round(cost, 6) for name, cost in self.cost_by_task().items()
            },
            "remaining_budget_usd": (
                None
                if self.remaining_budget_usd() is None
                else round(self.remaining_budget_usd(), 6)
            ),
        }
