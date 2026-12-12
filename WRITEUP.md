# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture
The agent is built as an explicit LangGraph `StateGraph` (`src/talent_scout/graph.py`) backed by a strongly typed `AgentState` (`TypedDict` + Pydantic models in `src/talent_scout/state.py`), a `MemorySaver` checkpointer, and an `InMemoryStore` for cross-run user preferences (e.g., preferred reporting currency).

Two design principles shaped the graph:
1. **Explicit decision boundaries in graph routing**: Every control-flow decision lives on conditional edges rather than hidden inside a monolithic prompt loop:
   - `route_after_intake`: branches between `clarify_request` (HITL pause) and `plan_search` based on `clarification_completed`.
   - `route_after_plan`: supports an optional second HITL pause (`approve_plan`) when `require_plan_approval=True`, while keeping clear requests frictionless by default.
   - `route_after_fetch`: enforces the broadening retry cap (`search_retry_count < 2` when unique postings `< 15`), handles the zero-posting edge case, and otherwise fans out parallel `analyze_batch` workers via LangGraph's `Send` API.
2. **Separate semantic extraction from deterministic math**: LLMs excel at classifying relevance and normalizing messy skill names (`"Postgres"` → `"PostgreSQL"`), but miscalculate medians, IQRs, and per-posting skill shares across dozens of listings. Therefore, parallel `analyze_batch` nodes output per-posting `PostingExtraction` objects, and `aggregate_analysis` computes exact counts, recency buckets, employer frequency, P25/median/P75 compensation, and deduplicated skill percentages in Python/NumPy before `write_brief` synthesizes the `MarketBrief` Pydantic schema.

## 2. Human-in-the-Loop (HITL)
The Step 2 pause is implemented in `clarify_request_node` using LangGraph's native `interrupt(payload)` primitive. When `intake_request` flags an ambiguous role (e.g., `"Engineer"`) or broad geography (e.g., `"Texas"`), execution suspends at `clarify_request`, checkpoints state under the active `thread_id`, and returns a structured payload containing 1–3 targeted questions.

Both the CLI (`cli.py`) and the FastAPI + React Web UI (`src/talent_scout/api.py`, `frontend/src/App.tsx`) inspect `__interrupt__` and resume execution on the exact same `thread_id` via `graph.invoke(Command(resume=...), config=config)`. The resume handler normalizes free-text strings, lists, or key-value answer dicts into `ClarificationQA` records, merges them into `hiring_request.extra_context`, sets `clarification_completed=True` (preventing infinite clarification loops even if the user answers vaguely), and hands control to `plan_search`.

## 3. Failure Modes (Honest Assessment)
- **Truncated Adzuna descriptions**: Adzuna's search endpoint returns description snippets rather than full job posts, which can cause secondary skills mentioned late in a JD to be missed.
- **Imperfect salary period inference**: Some employers omit `"per hour"` or `"per month"` in snippets; while our normalizer checks regexes and low-number heuristics, edge-case contractor rates or part-time annual salaries can occasionally be misbucketed.
- **Ambiguous location strings**: Adzuna expects a 2-letter country code in the URL path (`in`, `us`, `gb`, etc.). Unusual city names or multi-country remote requests can be misrouted by the LLM if `inferred_country_code` guesses wrong, yielding sparse results until Retry 2 widens to nationwide.
- **Groq tool-calling & structured-output variance**: Smaller or rate-limited Groq models occasionally emit malformed tool calls or schema mismatches; we mitigate this with `openai/gpt-oss-120b` → `openai/gpt-oss-20b` fallbacks, `tenacity` retries, and deterministic fallback extraction/planning so runs degrade gracefully instead of crashing.

## 4. What's Next
With more time, I would add:
1. **Persistent checkpointing & Store** (`SqliteSaver` / `PostgresStore`) so threads and user preferences survive server restarts.
2. **Multi-source job aggregation** (e.g., combining Adzuna with Greenhouse/Lever public boards or live FX rates) to reduce single-board bias and snippet truncation.
3. **Full-text JD enrichment & embedding clustering** for deeper skill taxonomy normalization and automated title-level seniority calibration.
4. **Automated eval suite** measuring brief grounding (verifying every cited number against `AggregatedMetrics`) across a benchmark set of 20+ roles and geographies.
