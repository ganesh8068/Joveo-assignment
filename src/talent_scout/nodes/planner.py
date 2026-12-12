"""Step 3a nodes: Plan the search, optional HITL plan approval, and search broadening."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from talent_scout.config import COUNTRY_TO_CURRENCY, get_settings, invoke_structured_with_retry
from talent_scout.prompts import BROADEN_PLAN_SYSTEM, PLANNER_SYSTEM
from talent_scout.state import AgentState, SearchPlan

logger = logging.getLogger(__name__)


def _fallback_search_plan(state: AgentState) -> SearchPlan:
    req = state["hiring_request"]
    assessment = state.get("clarification_assessment")
    code = assessment.inferred_country_code if assessment else "us"
    if code not in COUNTRY_TO_CURRENCY:
        code = "us"
    role = req.role.strip()
    if req.seniority and req.seniority.lower() not in role.lower():
        variants = [f"{req.seniority} {role}", role]
    else:
        variants = [role]
    return SearchPlan(
        primary_role=role,
        title_variants=variants,
        location=req.location.strip(),
        country_code=code,
        max_days_old=30,
        target_postings=get_settings().target_postings,
        work_mode_filter=req.work_mode,
    )


def plan_search_node(state: AgentState) -> dict[str, Any]:
    """Create a structured SearchPlan from the hiring request and any clarifications."""
    req = state["hiring_request"]
    assessment = state.get("clarification_assessment")
    clarifications = state.get("clarifications") or []

    qa_text = "\n".join(f"- Q: {qa.question}\n  A: {qa.answer}" for qa in clarifications) or "None"
    prompt = (
        f"Role: {req.role}\n"
        f"Location: {req.location}\n"
        f"Seniority: {req.seniority or 'Not specified'}\n"
        f"Work mode: {req.work_mode or 'Not specified'}\n"
        f"Currency: {req.currency or 'Not specified'}\n"
        f"Additional context: {req.extra_context or 'None'}\n"
        f"Inferred country code: {assessment.inferred_country_code if assessment else 'us'}\n"
        f"Clarifications:\n{qa_text}\n"
        f"Default target postings: {get_settings().target_postings}"
    )

    try:
        plan = invoke_structured_with_retry(
            SearchPlan,
            [SystemMessage(content=PLANNER_SYSTEM), HumanMessage(content=prompt)],
        )
    except Exception as exc:
        logger.warning("LLM search planner failed (%s); using deterministic fallback plan.", exc)
        plan = _fallback_search_plan(state)

    code = plan.country_code.lower().strip()
    if code not in COUNTRY_TO_CURRENCY:
        code = assessment.inferred_country_code if (assessment and assessment.inferred_country_code in COUNTRY_TO_CURRENCY) else "us"
        plan = plan.model_copy(update={"country_code": code})

    return {
        "search_plan": plan,
        "plan_approved": not state.get("require_plan_approval", False),
    }


def approve_plan_node(state: AgentState) -> dict[str, Any]:
    """Optional second HITL pause allowing the user to review or tweak the SearchPlan."""
    plan = state.get("search_plan")
    if plan is None:
        return {"plan_approved": True}

    payload = {
        "type": "plan_approval",
        "search_plan": plan.model_dump(),
        "instructions": "Approve the search plan or send updated fields (title_variants, location, max_days_old, target_postings).",
    }
    decision = interrupt(payload)

    if isinstance(decision, dict):
        updates: dict[str, Any] = {}
        for field in ("primary_role", "title_variants", "location", "country_code", "max_days_old", "target_postings"):
            if field in decision and decision[field] is not None:
                updates[field] = decision[field]
        if updates:
            plan = plan.model_copy(update=updates)

    return {
        "search_plan": plan,
        "plan_approved": True,
    }


def broaden_search_node(state: AgentState) -> dict[str, Any]:
    """Broaden the SearchPlan after too few postings were gathered (max 2 retries)."""
    plan = state.get("search_plan") or _fallback_search_plan(state)
    next_retry = state.get("search_retry_count", 0) + 1
    current_count = len(state.get("postings") or [])

    prompt = (
        f"Current SearchPlan: {plan.model_dump_json()}\n"
        f"Postings found so far: {current_count}\n"
        f"Retry number: {next_retry} of {get_settings().max_search_retries}"
    )

    try:
        broadened = invoke_structured_with_retry(
            SearchPlan,
            [
                SystemMessage(content=BROADEN_PLAN_SYSTEM.format(retry_num=next_retry)),
                HumanMessage(content=prompt),
            ],
        )
    except Exception as exc:
        logger.warning("LLM broaden_search failed (%s); applying deterministic broadening.", exc)
        broadened = plan.model_copy()

    # Deterministic guarantee that the search actually broadens across retries
    notes = list(broadened.broadening_notes or plan.broadening_notes)
    new_days = max(broadened.max_days_old, 60 if next_retry == 1 else 120)
    new_location = broadened.location
    if next_retry >= 2:
        # On final retry, expand to nationwide within country_code if location was narrow
        new_location = ""
        notes.append(f"Retry {next_retry}: Expanded location to nationwide ({broadened.country_code.upper()}) and recency to {new_days} days.")
    else:
        notes.append(f"Retry {next_retry}: Expanded title variants and recency window to {new_days} days.")

    code = broadened.country_code.lower().strip()
    if code not in COUNTRY_TO_CURRENCY:
        code = plan.country_code

    broadened = broadened.model_copy(
        update={
            "country_code": code,
            "location": new_location,
            "max_days_old": min(new_days, 180),
            "broadening_notes": notes,
        }
    )

    return {
        "search_plan": broadened,
        "search_retry_count": next_retry,
    }
