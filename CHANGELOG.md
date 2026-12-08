# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-08

### Added

- Model catalog (`Model`, `ModelRegistry`) with per-1K-token input/output
  prices, context limits, and capability tiers 1-5, plus a bundled sample
  catalog (`default_registry`) covering every tier.
- Complexity- and budget-aware routing (`Router`, `RoutingRequest`,
  `RoutingDecision`): picks the cheapest model whose tier covers the task
  and whose context fits, honoring a preferred model when it qualifies.
- Per-request budget caps with two outcomes: `BudgetExceededError` when
  nothing qualified fits, or an optional one-tier downgrade
  (`allow_downgrade=True`) marked on the decision.
- Ordered fallback chains (`Router.build_fallback_chain`) and runtime
  fallback via the `unavailable` parameter for provider outages.
- Character-level token estimation for mixed Chinese/English text
  (`estimate_tokens`, `estimate_tokens_detailed`,
  `estimate_messages_tokens`), documented as a heuristic estimate rather
  than a billing-grade tokenizer.
- Cost tracking (`CostTracker`) with cumulative totals, per-model and
  per-task aggregates, remaining-budget reporting, and one-shot budget
  threshold alerts (`BudgetAlert`).
- `UnknownModelError` for unregistered model names across the router and
  the tracker.
- Runnable end-to-end demo in `examples/demo.py` and a `unittest` suite
  covering routing selection, budget handling, token-estimation bounds,
  fallback order, aggregation correctness, and unknown-model errors.
