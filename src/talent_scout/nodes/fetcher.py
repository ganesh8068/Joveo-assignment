"""Step 3b node: Tool-calling fetcher using Adzuna search_jobs @tool + deduplication."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.config import build_chat_model
from talent_scout.prompts import FETCHER_TOOL_SYSTEM
from talent_scout.state import AgentState, FetchAttempt, JobPosting
from talent_scout.tools.jobs_api import deduplicate_postings, search_jobs

logger = logging.getLogger(__name__)


def _execute_tool_calls(tool_calls: list[dict[str, Any]]) -> tuple[list[JobPosting], list[dict[str, Any]], int, list[str]]:
    """Run emitted search_jobs tool calls and collect normalized postings + diagnostics."""
    collected: list[JobPosting] = []
    queries_run: list[dict[str, Any]] = []
    raw_count = 0
    api_errors: list[str] = []

    for call in tool_calls:
        if call.get("name") != "search_jobs":
            continue
        args = call.get("args") or {}
        queries_run.append(args)
        try:
            result = search_jobs.invoke(args)
        except Exception as exc:
            msg = f"Tool execution exception for args {args}: {exc}"
            logger.warning(msg)
            api_errors.append(msg)
            continue

        if not result.get("ok"):
            err = result.get("error") or "Unknown jobs API failure"
            api_errors.append(err)
            continue

        for raw_item in result.get("postings") or []:
            raw_count += 1
            try:
                collected.append(JobPosting.model_validate(raw_item))
            except Exception as exc:
                logger.debug("Skipping malformed posting item: %s", exc)

    return collected, queries_run, raw_count, api_errors


def fetch_postings_node(state: AgentState) -> dict[str, Any]:
    """Let the LLM decide how to invoke `search_jobs`, run the tool calls, and deduplicate."""
    plan = state.get("search_plan")
    existing_postings = list(state.get("postings") or [])
    attempt_num = len(state.get("fetch_attempts") or []) + 1

    if plan is None:
        return {
            "errors": ["fetch_postings_node called without a SearchPlan."],
        }

    model_with_tools = build_chat_model(temperature=0.0).bind_tools([search_jobs])
    prompt = (
        f"Execute job search tool calls for this SearchPlan (attempt #{attempt_num}):\n"
        f"- Primary role: {plan.primary_role}\n"
        f"- Title variants: {plan.title_variants}\n"
        f"- Location (`where`): '{plan.location}' (empty means nationwide)\n"
        f"- Country (`country`): '{plan.country_code}'\n"
        f"- Max days old: {plan.max_days_old}\n"
        f"- Target postings: {plan.target_postings}\n"
        f"- Postings collected so far: {len(existing_postings)}"
    )

    tool_calls: list[dict[str, Any]] = []
    try:
        ai_msg = model_with_tools.invoke(
            [
                SystemMessage(content=FETCHER_TOOL_SYSTEM),
                HumanMessage(content=prompt),
            ]
        )
        tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])
    except Exception as exc:
        logger.warning("LLM tool-calling invocation failed (%s); using deterministic fallback call.", exc)

    # Graceful fallback if the LLM failed or returned no tool calls
    if not tool_calls:
        tool_calls = [
            {
                "name": "search_jobs",
                "args": {
                    "what": variant,
                    "where": plan.location,
                    "country": plan.country_code,
                    "page": 1,
                    "results_per_page": 50,
                    "max_days_old": plan.max_days_old,
                },
            }
            for variant in plan.title_variants[:2]
        ]

    # Cap excessive tool calls in a single pass to protect API quotas
    tool_calls = tool_calls[:5]

    new_postings, queries_run, raw_count, api_errors = _execute_tool_calls(tool_calls)
    merged = deduplicate_postings(existing_postings + new_postings)

    attempt = FetchAttempt(
        attempt_number=attempt_num,
        queries_executed=queries_run,
        raw_results_count=raw_count,
        unique_total_after_dedupe=len(merged),
        api_errors=api_errors,
    )

    return {
        "postings": merged,
        "fetch_attempts": list(state.get("fetch_attempts") or []) + [attempt],
        "errors": api_errors,
    }
