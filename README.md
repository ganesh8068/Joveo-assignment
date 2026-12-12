# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain** (Groq + Adzuna Jobs API), **FastAPI**, and **React** that turns a hiring request into an evidence-backed talent market brief — covering demand & volume, compensation benchmarks, top skills, and hiring difficulty.

---

## Architecture Overview

The workflow is modeled as an explicit LangGraph `StateGraph` (`src/talent_scout/graph.py`) with a typed `AgentState` schema (`src/talent_scout/state.py`), a `MemorySaver` checkpointer for thread-level pause/resume, and an `InMemoryStore` for cross-run user preferences (such as preferred currency).

```mermaid
flowchart TD
    START([START]) --> intake_request[intake_request]
    intake_request -->|ambiguous| clarify_request["clarify_request (HITL interrupt)"]
    intake_request -->|clear| plan_search[plan_search]
    clarify_request -->|Command resume| plan_search
    plan_search -->|optional 2nd HITL| approve_plan["approve_plan (HITL interrupt)"]
    plan_search -->|default| fetch_postings["fetch_postings (@tool search_jobs)"]
    approve_plan -->|Command resume| fetch_postings
    fetch_postings -->|too few & retries < 2| broaden_search[broaden_search]
    broaden_search --> fetch_postings
    fetch_postings -->|Send fan-out batches| analyze_batch["analyze_batch (parallel LLM extraction)"]
    fetch_postings -->|0 postings| aggregate_analysis[aggregate_analysis]
    analyze_batch --> aggregate_analysis["aggregate_analysis (deterministic math)"]
    aggregate_analysis --> write_brief["write_brief (Pydantic MarketBrief + Store)"]
    write_brief --> END([END])
```

### Key Design Choices
- **Hybrid LLM + Deterministic Analytics**: The LLM handles semantic tasks (ambiguity detection, search planning, `search_jobs` tool calling, posting relevance filtering, skill extraction/variant merging, and narrative synthesis), while Python/NumPy computes exact posting counts, recency breakdowns, employer counts, median, and middle 50% (IQR) salaries directly from verified `JobPosting` records.
- **Disclosed vs. Predicted Pay Separation**: Adzuna returns `salary_is_predicted=1` for algorithmically estimated salaries. Those are excluded from employer-disclosed pay disclosure shares and percentile calculations so pay transparency is never overstated.
- **Parallel Batch Analysis (`Send` API)**: Deduplicated postings are sliced into batches (default 40 postings/batch) and dispatched in parallel via `langgraph.types.Send`, keeping >200-posting runs within context limits.
- **Fallback & Retry Resilience**: Structured LLM calls use `ChatGroq` (`openai/gpt-oss-120b` with `method="json_schema"`) falling back to `openai/gpt-oss-20b` + `tenacity` retries; the Adzuna `@tool` retries HTTP 429/5xx and handles timeouts without crashing the run.
- **React + FastAPI Web Workbench**: `src/talent_scout/api.py` exposes `/api/runs`, `/api/runs/{thread_id}/resume`, and `/api/preferences/{user_id}` to a React + Vite TypeScript UI (`frontend/`), handling both HITL pauses and exporting Markdown/JSON briefs.

### Confidence Thresholds
| Dimension | `High` | `Medium` | `Low` |
| --- | --- | --- | --- |
| **Demand / Skills / Competition** | `>= 30` relevant postings | `10–29` relevant postings | `< 10` relevant postings |
| **Compensation** | `>= 10` employer-disclosed salaries **and** `>= 30%` disclosure share | `3–9` disclosed salaries **or** `>= 10%` disclosure share | `< 3` disclosed salaries and `< 10%` disclosure share |

---

## Setup

### 1. Prerequisites
- Python 3.11+
- Node.js 18+ & npm (for the React Web UI)
- A free [Groq API key](https://console.groq.com/)
- Free [Adzuna API credentials](https://developer.adzuna.com/) (`ADZUNA_APP_ID` and `ADZUNA_APP_KEY`)

### 2. Clone & Install Dependencies
```bash
git clone https://github.com/ganesh8068/Joveo-assignment.git
cd Joveo-assignment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -e .
npm --prefix frontend install
```
*(Or with `uv`: `uv venv .venv && uv pip install -r requirements.txt -e .`)*

### 3. Configure Environment
```bash
cp .env.example .env
```
Edit `.env` and set `GROQ_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY`. Never commit `.env`.

---

## How to Run

### Option A: React Web UI + FastAPI Backend
**Development mode (hot reload):**
```bash
# Terminal 1: FastAPI backend (port 8000)
.venv/bin/uvicorn talent_scout.api:app --reload --port 8000

# Terminal 2: React + Vite dev server (port 5173, proxies /api -> :8000)
npm --prefix frontend run dev
```
Then open `http://localhost:5173`.

**Single-server production bundle:**
```bash
npm --prefix frontend run build
.venv/bin/uvicorn talent_scout.api:app --port 8000
```
Then open `http://localhost:8000`.

### Option B: CLI Runner
Clear request (runs straight through):
```bash
.venv/bin/python cli.py --role "Data Analyst" --location "Bangalore"
```

Ambiguous request (triggers Step 2 `interrupt()` and prompts for answers):
```bash
.venv/bin/python cli.py --role "Engineer" --location "Texas"
```

Optional second HITL pause (review/edit search plan before fetching):
```bash
.venv/bin/python cli.py --role "Data Analyst" --location "Bangalore" --approve-plan
```

### Option C: Sample Runs (`samples/`)
Pre-generated live sample runs (JSON, Markdown, and HITL interaction logs) are included in:
- Clear request: [`samples/01_clear_data_analyst_bangalore/`](samples/01_clear_data_analyst_bangalore/brief.md)
- Ambiguous HITL request: [`samples/02_ambiguous_engineer_texas/`](samples/02_ambiguous_engineer_texas/brief.md)

To regenerate both scenarios against live APIs:
```bash
.venv/bin/python scripts/run_samples.py
```

### Option D: Run Tests (Mocked APIs — No Keys Required)
Runs all 17 unit, graph-routing, schema, and FastAPI tests offline:
```bash
.venv/bin/pytest -v
```

---

## Project Structure
```text
├── cli.py                        # Interactive Rich CLI runner
├── WRITEUP.md                    # 1-page architecture & reflection write-up
├── .env.example                  # Template environment variables
├── pyproject.toml / requirements.txt
├── frontend/                     # React + Vite + TypeScript Web UI
│   ├── src/
│   │   ├── App.tsx               # Intake form, HITL pause/resume views, brief dashboard
│   │   ├── types.ts              # TypeScript interfaces matching Pydantic schemas
│   │   └── styles.css
│   └── vite.config.ts
├── scripts/
│   └── run_samples.py            # Live sample-run generator
├── samples/                      # Saved sample outputs (JSON, Markdown, HITL log)
├── src/talent_scout/
│   ├── api.py                    # FastAPI endpoints + static SPA serving
│   ├── config.py                 # Settings, thresholds, FX rates, Groq model + fallback
│   ├── state.py                  # Typed AgentState & Pydantic domain/brief schemas
│   ├── prompts.py                # Node system prompts
│   ├── formatters.py             # MarketBrief -> Markdown renderer
│   ├── graph.py                  # Explicit StateGraph, conditional edges, Send, Store
│   ├── tools/jobs_api.py         # Adzuna @tool, rate-limit/timeout handling, dedupe
│   └── nodes/                    # intake, clarify, planner, fetcher, analyzer, writer
└── tests/                        # Graph routing, API, schema, and edge-case tests
```

---

## Known Limitations
1. **Snippet-level descriptions**: Adzuna search responses return truncated job description excerpts (~300–600 chars) rather than full JD pages, so rare/deeply-buried skills can be undercounted.
2. **Static FX & annualization heuristics**: Multi-currency normalization uses static approximate FX rates (`USD_PER_UNIT` in `config.py`), and hourly-to-annual conversion assumes 2,080 hours/year.
3. **In-memory persistence**: `MemorySaver` and `InMemoryStore` persist across turns/runs within a running process (CLI session or FastAPI server) but reset on process restart; swapping in `SqliteSaver` / `PostgresStore` makes them durable across restarts.
4. **Adzuna country coverage**: Queries map to Adzuna's supported country endpoints (e.g., `us`, `in`, `gb`, `de`, `ca`, `au`, `sg`); unsupported countries fall back with explicit caveats in `run_notes`.
