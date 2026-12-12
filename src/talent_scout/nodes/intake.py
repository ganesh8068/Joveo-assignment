"""Step 1 node: Intake hiring request, load stored preferences, and assess clarity."""

from __future__ import annotations

import logging
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore

from talent_scout.config import COUNTRY_TO_CURRENCY, invoke_structured_with_retry
from talent_scout.prompts import INTAKE_CLARITY_SYSTEM
from talent_scout.state import AgentState, ClarificationAssessment, HiringRequest

logger = logging.getLogger(__name__)

_AMBIGUOUS_SINGLE_ROLES = {
    "engineer",
    "developer",
    "analyst",
    "manager",
    "designer",
    "consultant",
    "architect",
    "specialist",
    "associate",
    "intern",
    "lead",
}

_BROAD_LOCATIONS = {
    "texas",
    "california",
    "florida",
    "new york",
    "india",
    "usa",
    "us",
    "united states",
    "uk",
    "united kingdom",
    "canada",
    "australia",
    "germany",
    "europe",
}


def _heuristic_ambiguity_fallback(req: HiringRequest) -> tuple[bool, list[str]]:
    """Deterministic safety net if the request is obviously underspecified."""
    questions: list[str] = []
    role_clean = req.role.strip().lower()
    loc_clean = req.location.strip().lower()

    if not role_clean or role_clean in _AMBIGUOUS_SINGLE_ROLES:
        questions.append(
            f"What specific discipline or specialization do you mean by '{req.role or 'this role'}' "
            "(e.g., Software, Data, Mechanical, Civil)?"
        )
    if not loc_clean or loc_clean in _BROAD_LOCATIONS:
        questions.append(
            f"For '{req.location or 'location'}', are you targeting a specific city/metro "
            "or the entire state/country?"
        )
    return (len(questions) == 0), questions[:3]


def intake_request_node(
    state: AgentState,
    store: Optional[BaseStore] = None,
) -> dict[str, Any]:
    """Normalize the hiring request, read long-term preferences, and decide if clarification is needed."""
    req = state["hiring_request"]
    user_id = state.get("user_id") or "default_user"
    applied_prefs: list[str] = []

    # Stretch goal: read remembered user preferences (e.g. currency) from LangGraph Store
    if store is not None:
        try:
            item = store.get(("preferences", user_id), "profile")
            if item and isinstance(item.value, dict):
                saved_currency = item.value.get("currency")
                if saved_currency and not req.currency:
                    req = req.model_copy(update={"currency": str(saved_currency).upper()})
                    applied_prefs.append(f"Loaded preferred currency '{req.currency}' from long-term memory.")
                saved_work_mode = item.value.get("work_mode")
                if saved_work_mode and not req.work_mode:
                    req = req.model_copy(update={"work_mode": saved_work_mode})
        except Exception as exc:
            logger.warning("Failed reading LangGraph Store preferences: %s", exc)

    user_prompt = (
        f"Role: {req.role}\n"
        f"Location: {req.location}\n"
        f"Seniority: {req.seniority or 'Not specified'}\n"
        f"Work mode: {req.work_mode or 'Not specified'}\n"
        f"Currency preference: {req.currency or 'Not specified'}\n"
        f"Additional context: {req.extra_context or state.get('raw_input') or 'None'}"
    )

    try:
        assessment = invoke_structured_with_retry(
            ClarificationAssessment,
            [
                SystemMessage(content=INTAKE_CLARITY_SYSTEM),
                HumanMessage(content=user_prompt),
            ],
        )
    except Exception as exc:
        logger.warning("LLM clarity check failed (%s); falling back to heuristic check.", exc)
        clear, q_list = _heuristic_ambiguity_fallback(req)
        assessment = ClarificationAssessment(
            is_clear=clear,
            reason="Assessed via fallback heuristic because LLM clarity check failed.",
            questions=q_list,
            inferred_country_code="us",
            inferred_currency=req.currency or "USD",
        )

    # Enforce deterministic safety net for glaring ambiguity (e.g. "Engineer", "Texas")
    heuristic_clear, heuristic_qs = _heuristic_ambiguity_fallback(req)
    if not heuristic_clear and assessment.is_clear:
        assessment = assessment.model_copy(
            update={
                "is_clear": False,
                "reason": "Role or location is too broad for targeted job search without clarification.",
                "questions": heuristic_qs,
            }
        )

    if not assessment.is_clear and not assessment.questions:
        assessment = assessment.model_copy(
            update={
                "questions": [
                    f"Could you clarify the exact specialization, seniority, or target city for '{req.role}' in '{req.location}'?"
                ]
            }
        )

    # Normalize country code and currency
    code = assessment.inferred_country_code.lower().strip()
    if code not in COUNTRY_TO_CURRENCY:
        code = "us"
    inferred_currency = (req.currency or assessment.inferred_currency or COUNTRY_TO_CURRENCY[code]).upper()
    assessment = assessment.model_copy(
        update={
            "inferred_country_code": code,
            "inferred_currency": inferred_currency,
            "questions": assessment.questions[:3],
        }
    )

    if not req.currency:
        req = req.model_copy(update={"currency": inferred_currency})

    if applied_prefs:
        extra = (req.extra_context + " | " if req.extra_context else "") + " ".join(applied_prefs)
        req = req.model_copy(update={"extra_context": extra})

    return {
        "hiring_request": req,
        "clarification_assessment": assessment,
        "clarification_completed": assessment.is_clear,
    }
