"""End-to-end demo: routing, fallback, token estimation, and budgets.

Run from the repository root:

    PYTHONPATH=src python3 examples/demo.py
"""

from llm_cost_router import (
    BudgetExceededError,
    ComplexityTier,
    CostTracker,
    Router,
    RoutingRequest,
    default_registry,
    estimate_tokens_detailed,
)


def main() -> None:
    registry = default_registry()
    router = Router(registry)

    print("== Model catalog (sample prices, USD per 1K tokens) ==")
    for model in registry.all():
        print(
            f"{model.name:<16} tier={model.tier} "
            f"in=${model.input_price_per_1k:.5f} "
            f"out=${model.output_price_per_1k:.5f} "
            f"context={model.context_limit}"
        )

    print("\n== Token estimation (heuristic estimate, not billing-grade) ==")
    samples = [
        "Summarize this quarterly report in three bullet points.",
        "请把这份季度报告总结成三条要点，并标注风险。",
        "Translate 季度报告 to English and keep the numbers unchanged.",
    ]
    for text in samples:
        estimate = estimate_tokens_detailed(text)
        print(
            f"chars={estimate.char_count:>3} cjk={estimate.cjk_chars:>3} "
            f"other={estimate.other_chars:>3} -> ~{estimate.total_tokens} tokens"
        )

    print("\n== Routing by complexity and budget ==")
    jobs = [
        ("tag a support ticket", ComplexityTier.TRIVIAL, 400, 60, None),
        ("draft a product summary", ComplexityTier.MODERATE, 2_000, 500, None),
        ("debug a race condition", ComplexityTier.COMPLEX, 6_000, 1_500, 0.06),
        ("expert review, tight budget", ComplexityTier.EXPERT, 6_000, 1_500, 0.06),
        ("expert review, no budget room", ComplexityTier.EXPERT, 6_000, 1_500, 0.01),
    ]
    tracker = CostTracker(registry)
    tracker.set_budget(0.10, thresholds=(0.5, 1.0))

    for label, complexity, in_tokens, out_tokens, budget in jobs:
        request = RoutingRequest(
            complexity=complexity,
            input_tokens=in_tokens,
            expected_output_tokens=out_tokens,
            budget_usd=budget,
            allow_downgrade=True,
        )
        try:
            decision = router.route(request)
        except BudgetExceededError as exc:
            print(f"{label:<28} REJECTED: {exc}")
            continue
        note = " (downgraded)" if decision.downgraded else ""
        print(
            f"{label:<28} -> {decision.model_name:<16} "
            f"${decision.estimated_cost_usd:.6f}{note}"
        )
        alert = tracker.record(
            decision.model_name, in_tokens, out_tokens, task=label
        )
        if alert is not None:
            print(f"{'':<28}    {alert.message}")

    print("\n== Fallback when the preferred model is unavailable ==")
    request = RoutingRequest(
        complexity=ComplexityTier.MODERATE,
        input_text="Write a release note for version 2.0.",
        expected_output_tokens=300,
        preferred_model="balance-pro",
    )
    print(f"fallback chain: {router.build_fallback_chain(request)}")
    decision = router.route(request, unavailable=frozenset({"balance-pro"}))
    print(
        f"balance-pro unavailable -> routed to {decision.model_name} "
        f"(${decision.estimated_cost_usd:.6f})"
    )

    print("\n== Cost summary ==")
    summary = tracker.summary()
    print(f"requests:          {summary['requests']}")
    print(f"total cost:        ${summary['total_cost_usd']:.6f}")
    print(f"input tokens:      {summary['total_input_tokens']}")
    print(f"output tokens:     {summary['total_output_tokens']}")
    print(f"remaining budget:  ${summary['remaining_budget_usd']:.6f}")
    print("cost by model:")
    for name, cost in summary["cost_by_model"].items():
        print(f"  {name:<16} ${cost:.6f}")
    print("cost by task:")
    for name, cost in summary["cost_by_task"].items():
        print(f"  {name:<28} ${cost:.6f}")


if __name__ == "__main__":
    main()
