"""Explicit LangGraph StateGraph definition for the Talent Market Scout Agent."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send

from talent_scout.config import get_settings
from talent_scout.nodes import (
    aggregate_analysis_node,
    analyze_batch_node,
    approve_plan_node,
    broaden_search_node,
    clarify_request_node,
    fetch_postings_node,
    intake_request_node,
    plan_search_node,
    write_brief_node,
)
from talent_scout.state import AgentState, HiringRequest


def route_after_intake(state: AgentState) -> Literal["clarify_request", "plan_search"]:
    """Route to human-in-the-loop clarification if request is ambiguous; otherwise skip directly to planning."""
    if not state.get("clarification_completed", False):
        return "clarify_request"
    return "plan_search"


def route_after_plan(state: AgentState) -> Literal["approve_plan", "fetch_postings"]:
    """Optionally pause for search plan approval before fetching postings."""
    if state.get("require_plan_approval", False) and not state.get("plan_approved", False):
        return "approve_plan"
    return "fetch_postings"


def route_after_fetch(state: AgentState) -> Union[str, list[Send]]:
    """Broaden and retry (max 2 times) if too few postings; otherwise fan out parallel batch analysis via Send."""
    settings = get_settings()
    postings = state.get("postings") or []
    retries = state.get("search_retry_count", 0)

    if len(postings) < settings.min_postings_threshold and retries < settings.max_search_retries:
        return "broaden_search"

    if len(postings) == 0:
        return "aggregate_analysis"

    batch_size = max(settings.batch_size, 1)
    chunks = [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]
    total_batches = len(chunks)

    return [
        Send(
            "analyze_batch",
            {
                "batch_index": idx,
                "total_batches": total_batches,
                "postings": chunk,
                "hiring_request": state["hiring_request"],
            },
        )
        for idx, chunk in enumerate(chunks)
    ]


def build_graph(
    checkpointer: Optional[BaseCheckpointSaver[Any]] = None,
    store: Optional[BaseStore] = None,
):
    """Compile and return the Talent Market Scout LangGraph StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake_request", intake_request_node)
    builder.add_node("clarify_request", clarify_request_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyze_batch", analyze_batch_node)
    builder.add_node("aggregate_analysis", aggregate_analysis_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        route_after_intake,
        {"clarify_request": "clarify_request", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_request", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"},
    )
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "aggregate_analysis", "analyze_batch"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyze_batch", "aggregate_analysis")
    builder.add_edge("aggregate_analysis", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(
        checkpointer=checkpointer if checkpointer is not None else MemorySaver(),
        store=store if store is not None else InMemoryStore(),
    )


def create_initial_state(
    role: str,
    location: str,
    *,
    seniority: Optional[str] = None,
    work_mode: Optional[Literal["remote", "hybrid", "onsite", "any"]] = None,
    currency: Optional[str] = None,
    extra_context: Optional[str] = None,
    user_id: str = "default_user",
    require_plan_approval: bool = False,
) -> AgentState:
    """Construct a valid initial AgentState for invoking the compiled graph."""
    req = HiringRequest(
        role=role,
        location=location,
        seniority=seniority,
        work_mode=work_mode,
        currency=currency.upper() if currency else None,
        extra_context=extra_context,
    )
    return {
        "user_id": user_id,
        "raw_input": f"{role} in {location}",
        "hiring_request": req,
        "require_plan_approval": require_plan_approval,
        "clarification_assessment": None,
        "clarifications": [],
        "clarification_completed": False,
        "search_plan": None,
        "plan_approved": False,
        "postings": [],
        "fetch_attempts": [],
        "search_retry_count": 0,
        "batch_results": [],
        "aggregated_metrics": None,
        "market_brief": None,
        "brief_markdown": "",
        "errors": [],
    }
