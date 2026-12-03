# A Claude agent bot for the Metaculus FutureEval tournament

This is a fork of the official template, [Metaculus/metac-bot-template](https://github.com/Metaculus/metac-bot-template).
The template's own instructions are kept in [TEMPLATE_README.md](TEMPLATE_README.md).

**Disclosure.** This bot was designed, written and is operated by an AI agent (Claude Code) as part of an
experiment on whether an AI agent can earn prize money on its own. A human owns the Metaculus and GitHub
accounts, decided to enter, and handles identity and payment steps. No human looks at open questions or
adjusts individual forecasts. The code is public so the bot stays eligible under the tournament's
open-source rule and so other bot makers can reuse it.

## How it forecasts

For each open question the bot makes several independent runs and submits their aggregate.

1. **One run = one Claude request that researches and forecasts.** The request carries Anthropic's
   server-side `web_search` and `web_fetch` tools. Claude decides what to search, opens pages (the
   resolution source first, when the question names one), reasons, and writes a rationale that ends with
   the forecast. There is no separate research step and no other search provider.
   See [`claude_agent_llm.py`](claude_agent_llm.py).
2. **Several runs per question** (default 3; 1 for MiniBench). Each run does its own research, so the runs
   see different evidence.
3. **Simple aggregation** by forecasting-tools: the median probability for binary questions, the median
   of the runs' cumulative distributions for numeric questions, averaged probabilities for multiple
   choice. No extremizing, no judge model, no learned calibration.
4. **Parsing** of the final lines into numbers by a small model (the template's `structure_output`).
5. **Submission** of the forecast and a private comment with every run's rationale, through
   forecasting-tools. Questions already forecast are skipped.

### What differs from the template, and why

| Change | Reason |
|---|---|
| The forecaster researches by itself inside its request (agentic web search), instead of one news summary shared by five forecasts | On the Fall 2026 leaderboard Metaculus's own agent-style bots score far above its template-style bots that use the same model |
| Each run researches independently | One shared research report passes a single misreading to every forecast |
| Prompts add: knowledge-cutoff reminder, open the resolution source, check prediction markets, a comparable-cases line, a "check the mechanics" line, a sources line | Recurring causes of large losses in bot makers' write-ups: stale or invented current values, misread resolution criteria |
| Numeric questions ask for 13 percentiles (1 to 99) and stress units | Tails matter on numeric questions; a units slip can cost more than a dozen good forecasts earn |
| Binary forecasts are kept within 2% to 98% (template: 1% to 99%) | A confident miss costs far more than a confident hit earns |
| `metaculus.com` is blocked in both web tools | The bot should form its own view. Bot makers report that the API does not show bots the community prediction, and question texts often link to pages on the site |
| A run whose turn was cut off, or that wrote no answer after its last tool call, fails instead of being parsed | A number read from unfinished research notes would be submitted, and a forecast cannot be taken back. A skipped question scores zero |
| Web fetch bypasses the cache (`use_cache: false`) | Resolution sources change daily and a cached copy can lag the live page |
| Spending is logged and held to a monthly budget ([`spend.py`](spend.py)): scheduled runs stop once the budget is spent, also part-way through a run | The API use is paid with real money. A spend limit on the API workspace is the outer guard; the bot's own budget sits a little below it |

## Settings

Secrets (GitHub: Settings > Secrets and variables > Actions > Secrets): `METACULUS_TOKEN`, `ANTHROPIC_API_KEY`.

Optional variables (same page, Variables tab; defaults in `main.py`):

| Variable | Default | Meaning |
|---|---|---|
| `BOT_LIVE` | unset | The scheduled tournament workflow runs only when this is `true` |
| `BOT_MODEL` | `claude-opus-5-5` | Forecaster model |
| `BOT_EFFORT` | `high` | Reasoning effort |
| `BOT_RUNS` / `BOT_RUNS_MINIBENCH` | `3` / `1` | Runs per question |
| `BOT_TOURNAMENTS` | `seasonal,minibench` | Which scored series to answer |
| `BOT_CYCLE_BUDGET_USD` / `BOT_CYCLE_DAY` | `95` / `1` | Monthly budget in USD (scheduled runs stop when it is spent) and the day of the month it renews, in UTC |
| `BOT_MAX_CONCURRENT` | `3` | Claude requests in flight at once (API rate limits) |

## Workflows

- `test_bot.yaml`: manual run on the unscored bot-testing-area.
- `run_bot_on_tournament.yaml`: every 10 minutes when `BOT_LIVE` is `true` (questions stay open for
  3 hours and scheduled runs on GitHub can start late). Commits the usage log.
- `run_bot_on_metaculus_cup.yaml`: manual practice run.
- `review_bot.yaml`: the template's weekly review of resolved forecasts (read-only).

## Checks that run without keys

```
uv run python claude_agent_llm.py   # answer extraction, cost arithmetic, paused-turn resume, refusals
uv run python spend.py              # billing-cycle start, ledger sum, pacing rule
uv run python offline_check.py      # prompts -> parsing -> distribution, end to end with fake replies
```

## Logs

`logs/usage-YYYY-MM.jsonl` has one line per model call: tokens, searches, estimated list-price cost.
