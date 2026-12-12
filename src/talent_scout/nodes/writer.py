"""Step 5 node: Generate structured MarketBrief (JSON + Markdown) and save preferences to Store."""

from __future__ import annotations

import logging
from typing import Any, Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from talent_scout.config import (
    CONFIDENCE_HIGH_MIN_DISCLOSED_COUNT,
    CONFIDENCE_HIGH_MIN_DISCLOSED_SHARE_PCT,
    CONFIDENCE_HIGH_MIN_POSTINGS,
    CONFIDENCE_MEDIUM_MIN_DISCLOSED_COUNT,
    CONFIDENCE_MEDIUM_MIN_DISCLOSED_SHARE_PCT,
    CONFIDENCE_MEDIUM_MIN_POSTINGS,
    invoke_structured_with_retry,
)
from talent_scout.formatters import render_brief_markdown
from talent_scout.prompts import BRIEF_WRITER_SYSTEM
from talent_scout.state import (
    AgentState,
    AggregatedMetrics,
    BriefInsight,
    BriefRecommendations,
    MarketBrief,
    RunNotes,
)

logger = logging.getLogger(__name__)


class _BriefNarrativeDraft(BaseModel):
    """LLM-authored sections of MarketBrief before attaching deterministic metrics & run_notes."""

    summary: str
    insights: list[BriefInsight] = Field(..., min_length=3, max_length=8)
    recommendations: BriefRecommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str
    assumptions: list[str] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)


def expected_confidence(category: str, metrics: AggregatedMetrics) -> tuple[Literal["High", "Medium", "Low"], int]:
    """Compute the deterministic confidence level and evidence count for a given insight category."""
    if category == "compensation":
        n = metrics.disclosed_count
        share = metrics.disclosed_share_pct
        if n >= CONFIDENCE_HIGH_MIN_DISCLOSED_COUNT and share >= CONFIDENCE_HIGH_MIN_DISCLOSED_SHARE_PCT:
            return "High", n
        if n >= CONFIDENCE_MEDIUM_MIN_DISCLOSED_COUNT or (n > 0 and share >= CONFIDENCE_MEDIUM_MIN_DISCLOSED_SHARE_PCT):
            return "Medium", n
        return "Low", n

    n = metrics.relevant_count
    if n >= CONFIDENCE_HIGH_MIN_POSTINGS:
        return "High", n
    if n >= CONFIDENCE_MEDIUM_MIN_POSTINGS:
        return "Medium", n
    return "Low", n


def _fallback_brief_draft(
    role: str,
    location: str,
    metrics: AggregatedMetrics,
) -> _BriefNarrativeDraft:
    """Deterministic fallback brief if LLM generation fails."""
    dem_conf, dem_n = expected_confidence("demand", metrics)
    comp_conf, comp_n = expected_confidence("compensation", metrics)
    skill_conf, skill_n = expected_confidence("skills", metrics)

    top_skill_names = [s["skill"] for s in metrics.top_skills[:5]] or ["Domain fundamentals"]
    if metrics.salary_median is not None:
        sal_str = (
            f"{metrics.currency} {metrics.salary_p25:,.0f} – {metrics.salary_p75:,.0f} "
            f"(median {metrics.currency} {metrics.salary_median:,.0f} {metrics.period})"
        )
    else:
        sal_str = f"Insufficient employer-disclosed {metrics.currency} pay data in sample"

    insights = [
        BriefInsight(
            category="demand",
            finding=f"Found {metrics.relevant_count} relevant active postings out of {metrics.total_fetched} deduplicated listings.",
            evidence_count=dem_n,
            confidence=dem_conf,
            confidence_rationale=f"Based on {dem_n} relevant postings (High >= {CONFIDENCE_HIGH_MIN_POSTINGS}, Medium >= {CONFIDENCE_MEDIUM_MIN_POSTINGS}).",
        ),
        BriefInsight(
            category="compensation",
            finding=(
                f"{metrics.disclosed_count} of {metrics.relevant_count} postings ({metrics.disclosed_share_pct:.1f}%) "
                f"disclose pay; median is {metrics.currency} {metrics.salary_median:,.0f}."
                if metrics.salary_median is not None
                else f"Only {metrics.disclosed_count} of {metrics.relevant_count} postings disclose employer pay."
            ),
            evidence_count=comp_n,
            confidence=comp_conf,
            confidence_rationale=f"Based on {comp_n} employer-disclosed salaries ({metrics.disclosed_share_pct:.1f}% disclosure).",
        ),
        BriefInsight(
            category="skills",
            finding=f"Top requested skills include {', '.join(top_skill_names[:5])}.",
            evidence_count=skill_n,
            confidence=skill_conf,
            confidence_rationale=f"Skill frequencies aggregated across {skill_n} relevant postings.",
        ),
    ]

    outlook: Literal["Favourable", "Competitive", "Hard to fill"] = (
        "Hard to fill" if metrics.relevant_count < 10 else "Competitive"
    )
    return _BriefNarrativeDraft(
        summary=(
            f"We analysed {metrics.relevant_count} relevant postings for {role} in {location}. "
            f"Employer pay disclosure stands at {metrics.disclosed_share_pct:.1f}%, and core demand centers on {', '.join(top_skill_names[:3])}."
        ),
        insights=insights,
        recommendations=BriefRecommendations(
            suggested_job_title=role,
            salary_band=sal_str,
            top_skills_to_lead=top_skill_names,
            sourcing_tip="Lead the job ad with top required technical skills and transparent compensation to boost apply conversion.",
        ),
        hiring_outlook=outlook,
        hiring_outlook_reason=(
            "Low active posting volume suggests a narrow or specialized market."
            if outlook == "Hard to fill"
            else "Multiple employers are actively competing for overlapping skill sets."
        ),
        assumptions=["Generated via deterministic fallback formatter because structured LLM call failed."],
        data_limitations=list(metrics.salary_notes),
    )


def write_brief_node(
    state: AgentState,
    store: Optional[BaseStore] = None,
) -> dict[str, Any]:
    """Synthesize the final MarketBrief JSON + Markdown and persist user preferences in Store."""
    req = state["hiring_request"]
    plan = state.get("search_plan")
    metrics = state.get("aggregated_metrics") or AggregatedMetrics(
        total_fetched=0,
        relevant_count=0,
        currency=req.currency or "USD",
    )
    clarifications = list(state.get("clarifications") or [])
    fetch_attempts = list(state.get("fetch_attempts") or [])
    retries_used = state.get("search_retry_count", 0)
    errors = list(state.get("errors") or [])

    resolved_location = plan.location if (plan and plan.location) else req.location
    resolved_role = plan.primary_role if plan else req.role

    queries_run: list[str] = []
    for fa in fetch_attempts:
        for q in fa.queries_executed:
            queries_run.append(
                f"what='{q.get('what', '')}', where='{q.get('where', '')}', country='{q.get('country', '')}', max_days_old={q.get('max_days_old', '')}"
            )

    prompt = (
        f"Role: {resolved_role}\n"
        f"Location: {resolved_location} (original request: {req.location})\n"
        f"Seniority: {req.seniority or 'Not specified'} | Work mode: {req.work_mode or 'Not specified'}\n"
        f"Search retries used: {retries_used} of 2\n"
        f"Broadening notes: {plan.broadening_notes if plan else []}\n"
        f"API/Processing warnings: {errors or 'None'}\n\n"
        f"Confidence Thresholds:\n"
        f"- Demand/Skills/Competition: High >= {CONFIDENCE_HIGH_MIN_POSTINGS} postings; "
        f"Medium >= {CONFIDENCE_MEDIUM_MIN_POSTINGS}; Low < {CONFIDENCE_MEDIUM_MIN_POSTINGS}\n"
        f"- Compensation: High >= {CONFIDENCE_HIGH_MIN_DISCLOSED_COUNT} disclosed AND >= {CONFIDENCE_HIGH_MIN_DISCLOSED_SHARE_PCT}% share; "
        f"Medium >= {CONFIDENCE_MEDIUM_MIN_DISCLOSED_COUNT} disclosed OR >= {CONFIDENCE_MEDIUM_MIN_DISCLOSED_SHARE_PCT}% share; Low otherwise\n\n"
        f"Verified Aggregated Metrics (JSON):\n{metrics.model_dump_json(indent=2)}"
    )

    try:
        draft = invoke_structured_with_retry(
            _BriefNarrativeDraft,
            [
                SystemMessage(content=BRIEF_WRITER_SYSTEM),
                HumanMessage(content=prompt),
            ],
            temperature=0.1,
        )
    except Exception as exc:
        logger.warning("LLM brief writer failed (%s); using deterministic fallback brief.", exc)
        draft = _fallback_brief_draft(resolved_role, resolved_location, metrics)

    # Programmatically enforce evidence_count & confidence consistency against thresholds
    validated_insights: list[BriefInsight] = []
    for ins in draft.insights:
        exp_conf, max_n = expected_confidence(ins.category, metrics)
        bounded_n = max_n if ins.evidence_count == 0 and max_n > 0 else min(ins.evidence_count, max_n)
        validated_insights.append(
            ins.model_copy(
                update={
                    "confidence": exp_conf,
                    "evidence_count": bounded_n,
                }
            )
        )

    assumptions = list(draft.assumptions)
    if plan and plan.broadening_notes:
        assumptions.extend(plan.broadening_notes)
    if retries_used >= 2 and metrics.relevant_count < 15:
        assumptions.append(
            f"Reached maximum of 2 search-broadening retries and proceeded with {metrics.relevant_count} available postings."
        )

    data_limitations = list(draft.data_limitations)
    for note in metrics.salary_notes:
        if note not in data_limitations:
            data_limitations.append(note)
    if errors:
        data_limitations.extend(errors[:5])

    run_notes = RunNotes(
        questions_asked=clarifications,
        postings_fetched=metrics.total_fetched,
        postings_analysed=metrics.relevant_count,
        search_retries_used=retries_used,
        search_queries_run=queries_run,
        assumptions=assumptions,
        data_limitations=data_limitations,
    )

    brief = MarketBrief(
        role=resolved_role,
        location=resolved_location,
        summary=draft.summary,
        insights=validated_insights,
        recommendations=draft.recommendations,
        hiring_outlook=draft.hiring_outlook,
        hiring_outlook_reason=draft.hiring_outlook_reason,
        metrics=metrics,
        run_notes=run_notes,
    )

    markdown = render_brief_markdown(brief)

    # Stretch goal: persist user's currency/work_mode preference in LangGraph Store
    if store is not None:
        user_id = state.get("user_id") or "default_user"
        try:
            store.put(
                ("preferences", user_id),
                "profile",
                {
                    "currency": metrics.currency,
                    "work_mode": req.work_mode,
                    "last_role": resolved_role,
                    "last_location": resolved_location,
                },
            )
        except Exception as exc:
            logger.warning("Failed persisting preferences to LangGraph Store: %s", exc)

    return {
        "market_brief": brief,
        "brief_markdown": markdown,
    }
