# llm-cost-router

Route every LLM request to the **cheapest model that can actually do the job** — given the task's complexity, a per-request budget cap, and each model's context limit. When the first choice is unavailable or over budget, the router walks a deterministic fallback chain instead of failing.

Zero dependencies. Pure Python 3.11+. MIT licensed.

## Features

- **Model catalog** — per-model input/output prices (USD per 1K tokens), context limits, and capability tiers 1–5, with a bundled sample catalog covering every tier.
- **Complexity- and budget-aware routing** — a model qualifies when its tier covers the task complexity and the request fits its context window; among qualified models the cheapest wins.
- **Budget caps with two outcomes** — over-budget requests are rejected with `BudgetExceededError`, or optionally downgraded one tier (`allow_downgrade=True`) and flagged on the decision.
- **Ordered fallback chains** — preferred model first when it qualifies, then cheapest-first; pass `unavailable={...}` at runtime to skip models hit by a provider outage.
- **Token estimation for mixed Chinese/English text** — a documented character-level heuristic so you can route and budget before sending a request (an estimate, not a billing-grade tokenizer — see [Token estimation](#token-estimation)).
- **Cost tracking and budget alerts** — cumulative spend, per-model and per-task aggregates, remaining budget, and one-shot alerts when spend crosses thresholds such as 50% and 100%.

## Installation

Requires Python 3.11 or newer. There are no runtime dependencies.

```bash
git clone <your-fork-url>
cd llm-cost-router
pip install -e .
```

Or run straight from the source tree without installing:

```bash
PYTHONPATH=src python3 examples/demo.py
```

## Quickstart

```python
from llm_cost_router import (
    ComplexityTier,
    Router,
    RoutingRequest,
    default_registry,
)

router = Router(default_registry())

decision = router.route(
    RoutingRequest(
        complexity=ComplexityTier.MODERATE,
        input_text="Summarize this report.",
        expected_output_tokens=400,
        budget_usd=0.01,
    )
)

print(decision.model_name, round(decision.estimated_cost_usd, 6))
print(decision.fallback_chain)
```

Output:

```text
balance-pro 0.001606
['balance-pro', 'reason-max']
```

`frontier-ultra` is absent from the chain because its estimated cost ($0.018006) exceeds the $0.01 budget. Routing considers only models that are qualified *and* affordable.

## How routing works

Each task declares a complexity tier:

| Tier | Name     | Typical work                                  |
|-----:|----------|-----------------------------------------------|
| 1    | trivial  | tagging, classification, format conversion    |
| 2    | simple   | short replies, extraction, rewriting          |
| 3    | moderate | summarization, drafting, Q&A over documents   |
| 4    | complex  | debugging, multi-step analysis, code changes  |
| 5    | expert   | deep reasoning, high-stakes review            |

For a `RoutingRequest`, the router:

1. Resolves input tokens (explicit `input_tokens`, or estimated from `input_text`).
2. Keeps models that are available, have `tier >= complexity`, and fit `input + expected_output` within their context limit.
3. Honors `preferred_model` when it survives step 2 and fits the budget.
4. Otherwise picks the cheapest remaining model. Ties break toward the lower tier, then by name, so results are deterministic.
5. If nothing qualified fits `budget_usd`: raises `BudgetExceededError` — or, with `allow_downgrade=True`, routes to the cheapest model **one tier below** the requested complexity that fits the budget and marks `decision.downgraded = True`.
6. If no model meets the tier/context requirements at all: raises `NoQualifiedModelError`. An unregistered `preferred_model` raises `UnknownModelError`.

### Fallback chains

`Router.build_fallback_chain(request)` returns the qualified, in-budget model names in the order they would be tried. At request time, pass the models that just failed:

```python
decision = router.route(request, unavailable=frozenset({"balance-pro"}))
# -> next model in the chain takes over
```

### Custom catalog

The bundled prices are illustrative snapshots for demonstration. Build your own registry with the prices you actually pay:

```python
from llm_cost_router import Model, ModelRegistry, Router

registry = ModelRegistry([
    Model(name="my-mini", provider="acme", input_price_per_1k=0.0002,
          output_price_per_1k=0.0008, context_limit=64_000, tier=2),
    Model(name="my-pro", provider="acme", input_price_per_1k=0.002,
          output_price_per_1k=0.008, context_limit=128_000, tier=4),
])
router = Router(registry)
```

## Token estimation

`estimate_tokens(text)` is a character-level heuristic for mixed Chinese/English text, designed for pre-flight routing and budgeting:

| Characters                              | Estimate        |
|-----------------------------------------|-----------------|
| CJK (Han, kana, Hangul)                 | ~0.67 tokens/char (≈1.5 chars/token) |
| Everything else (Latin, digits, space…) | ~0.25 tokens/char (≈4 chars/token)   |

The result is rounded up, is at least 1 for non-empty text, and never exceeds the character count. `estimate_tokens_detailed(text)` also returns the CJK/other character breakdown, and `estimate_messages_tokens(messages)` sums a list of messages.

> **This is an estimate, not a tokenizer.** Real token counts depend on the model's vocabulary and can differ materially. Use it to choose a model and sanity-check budgets; always reconcile billing against the token counts your provider reports.

## Cost tracking and budget alerts

```python
from llm_cost_router import CostTracker, default_registry

tracker = CostTracker(default_registry())
tracker.set_budget(0.10, thresholds=(0.5, 1.0))

alert = tracker.record("balance-pro", 2_000, 500, task="summary")
if alert is not None:
    print(alert.message)

print(tracker.summary())
```

Each threshold fires at most once per budget. Aggregates are available via `total_cost_usd()`, `cost_by_model()`, `cost_by_task()`, `requests_by_model()`, and `remaining_budget_usd()` (which may go negative once the budget is exceeded — that is the point of the 100% alert).

## Demo

`examples/demo.py` exercises the full flow — catalog, token estimation, routing with downgrade and rejection, budget alerts, fallback, and the final cost summary:

```bash
PYTHONPATH=src python3 examples/demo.py
```

Real output from that command:

```text
== Model catalog (sample prices, USD per 1K tokens) ==
balance-pro      tier=3 in=$0.00100 out=$0.00400 context=128000
eco-mini         tier=1 in=$0.00015 out=$0.00060 context=128000
frontier-ultra   tier=5 in=$0.01500 out=$0.04500 context=200000
reason-max       tier=4 in=$0.00500 out=$0.01500 context=200000
swift-7b         tier=2 in=$0.00020 out=$0.00080 context=32768

== Token estimation (heuristic estimate, not billing-grade) ==
chars= 55 cjk=  0 other= 55 -> ~14 tokens
chars= 22 cjk= 20 other=  2 -> ~14 tokens
chars= 57 cjk=  4 other= 53 -> ~16 tokens

== Routing by complexity and budget ==
tag a support ticket         -> eco-mini         $0.000096
draft a product summary      -> balance-pro      $0.004000
debug a race condition       -> reason-max       $0.052500
                                budget alert: spent $0.056596 of $0.100000 (56.6%), crossed the 50% threshold
expert review, tight budget  -> reason-max       $0.052500 (downgraded)
                                budget alert: spent $0.109096 of $0.100000 (109.1%), crossed the 100% threshold
expert review, no budget room REJECTED: cheapest qualified model 'frontier-ultra' costs $0.157500, over the $0.010000 budget

== Fallback when the preferred model is unavailable ==
fallback chain: ['balance-pro', 'reason-max', 'frontier-ultra']
balance-pro unavailable -> routed to reason-max ($0.004550)

== Cost summary ==
requests:          4
total cost:        $0.109096
input tokens:      14400
output tokens:     3560
remaining budget:  $-0.009096
cost by model:
  balance-pro      $0.004000
  eco-mini         $0.000096
  reason-max       $0.105000
cost by task:
  debug a race condition       $0.052500
  draft a product summary      $0.004000
  expert review, tight budget  $0.052500
  tag a support ticket         $0.000096
```

## API overview

| Symbol | Purpose |
|---|---|
| `Model` | One catalog entry: prices, context limit, tier, availability |
| `ModelRegistry` / `default_registry()` | Name-keyed catalog; bundled sample catalog |
| `ComplexityTier` | Tier constants 1–5 with names and validation |
| `Router.route(request, unavailable=...)` | Pick a model; returns `RoutingDecision` |
| `Router.build_fallback_chain(request)` | Ordered list of models that would be tried |
| `RoutingRequest` | Complexity, tokens or text, expected output, budget, preference |
| `RoutingDecision` | Chosen model, estimated cost, fallback chain, downgrade flag |
| `estimate_tokens` / `estimate_tokens_detailed` | Heuristic token counts (estimate only) |
| `CostTracker` | Usage records, aggregates, budget thresholds and alerts |
| `BudgetExceededError` / `NoQualifiedModelError` / `UnknownModelError` | Routing failure modes |

## Running the tests

The suite uses only the standard-library `unittest` framework:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

It covers routing selection (complexity matching and cheapest-first), budget rejection and downgrade, token-estimation bounds relative to character counts, fallback ordering, aggregation correctness, and unknown-model errors.

## Project structure

```text
llm-cost-router/
├── src/llm_cost_router/
│   ├── __init__.py     # public API
│   ├── models.py       # catalog, tiers, sample prices
│   ├── router.py       # routing, budgets, fallback chains
│   ├── tokens.py       # character-level token estimation
│   └── stats.py        # cost tracking and budget alerts
├── tests/              # unittest suite
├── examples/demo.py    # end-to-end demo
├── pyproject.toml
├── CHANGELOG.md
└── LICENSE
```

## Limitations

- Sample prices are illustrative; provider prices change — keep your registry current.
- Token estimation is a heuristic (see above); it is not a substitute for a model-specific tokenizer.
- Routing optimizes estimated cost only. Latency, quality differences within a tier, rate limits, and provider reliability are out of scope — encode them in tiers, availability, or your own candidate filtering.
- `CostTracker` is in-memory and single-process; persist `tracker.records` yourself if you need durable accounting.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
