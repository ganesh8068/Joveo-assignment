"""Typed LangGraph state schema and Pydantic domain models."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class HiringRequest(BaseModel):
    """Normalized hiring request captured at Step 1."""

    role: str = Field(..., description="Requested job role or title.")
    location: str = Field(..., description="Target city, state, country, or 'Remote'.")
    seniority: Optional[str] = Field(
        default=None,
        description="Optional seniority level (e.g., Junior, Mid, Senior, Staff, Lead).",
    )
    work_mode: Optional[Literal["remote", "hybrid", "onsite", "any"]] = Field(
        default=None,
        description="Optional work arrangement preference.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Optional 3-letter ISO currency code (e.g., USD, INR, GBP, EUR).",
    )
    extra_context: Optional[str] = Field(
        default=None,
        description="Any additional constraints or notes from the user.",
    )


class ClarificationAssessment(BaseModel):
    """LLM judgment on whether the hiring request needs human clarification."""

    is_clear: bool = Field(
        ...,
        description="True if role and location are specific enough to run a targeted job search.",
    )
    reason: str = Field(
        ...,
        description="Short explanation of why the request is clear or ambiguous.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions when is_clear is False.",
    )
    inferred_country_code: str = Field(
        default="us",
        description="Best-guess 2-letter Adzuna country code (e.g., 'us', 'in', 'gb').",
    )
    inferred_currency: str = Field(
        default="USD",
        description="Best-guess 3-letter ISO currency code based on location or user preference.",
    )


class ClarificationQA(BaseModel):
    """One clarifying question asked by the agent and the user's response."""

    question: str
    answer: str


class SearchPlan(BaseModel):
    """Structured search strategy used to query the jobs API."""

    primary_role: str = Field(..., description="Refined canonical role title.")
    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="2 to 5 realistic job title variations to query.",
    )
    location: str = Field(..., description="Resolved location string for job search.")
    country_code: str = Field(..., description="2-letter Adzuna country code (e.g. 'us', 'in', 'gb').")
    max_days_old: int = Field(default=30, ge=1, le=180, description="Posting recency window in days.")
    target_postings: int = Field(default=50, ge=10, le=300, description="Desired number of postings.")
    work_mode_filter: Optional[str] = Field(default=None, description="Remote/hybrid/onsite filter note.")
    broadening_notes: list[str] = Field(
        default_factory=list,
        description="History of search-broadening adjustments applied across retries.",
    )


class JobPosting(BaseModel):
    """Normalized representation of a real job posting returned by the jobs API."""

    id: str
    title: str
    company: str = "Unknown Employer"
    location: str = "Unspecified"
    country_code: str = "us"
    created: Optional[str] = None
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: str = "USD"
    salary_period: Literal["annual", "monthly", "hourly", "unknown"] = "annual"
    salary_is_predicted: bool = False
    contract_type: Optional[str] = None
    category: Optional[str] = None
    redirect_url: Optional[str] = None
    source_query: str = ""


class FetchAttempt(BaseModel):
    """Audit record of one fetch pass (initial or broadened retry)."""

    attempt_number: int
    queries_executed: list[dict[str, Any]] = Field(default_factory=list)
    raw_results_count: int = 0
    unique_total_after_dedupe: int = 0
    api_errors: list[str] = Field(default_factory=list)


class PostingExtraction(BaseModel):
    """Per-posting LLM extraction from a batch analysis call."""

    posting_id: str = Field(..., description="Exact ID of the posting being analyzed.")
    is_relevant: bool = Field(
        ...,
        description="Whether this posting actually matches the requested role and seniority.",
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct canonical skills/tools requested in this posting (no duplicates).",
    )
    inferred_salary_period: Optional[Literal["annual", "monthly", "hourly"]] = Field(
        default=None,
        description="If description states an explicit hourly/monthly/annual pay rate, indicate period.",
    )


class BatchAnalysisResult(BaseModel):
    """Structured output returned by one parallel `analyze_batch` node."""

    batch_index: int
    total_batches: int
    extractions: list[PostingExtraction] = Field(default_factory=list)
    qualitative_themes: list[str] = Field(
        default_factory=list,
        description="2 to 4 concise market themes observed in this batch.",
    )


class AggregatedMetrics(BaseModel):
    """Deterministic market metrics computed from verified relevant postings."""

    total_fetched: int
    relevant_count: int
    date_range: dict[str, Optional[str]] = Field(default_factory=dict)
    recency_breakdown: dict[str, int] = Field(default_factory=dict)
    top_employers: list[dict[str, Any]] = Field(default_factory=list)

    currency: str
    period: str = "annual"
    disclosed_count: int = 0
    predicted_only_count: int = 0
    missing_count: int = 0
    disclosed_share_pct: float = 0.0
    salary_min: Optional[float] = None
    salary_p25: Optional[float] = None
    salary_median: Optional[float] = None
    salary_p75: Optional[float] = None
    salary_max: Optional[float] = None
    salary_notes: list[str] = Field(default_factory=list)

    top_skills: list[dict[str, Any]] = Field(default_factory=list)
    qualitative_themes: list[str] = Field(default_factory=list)


class BriefInsight(BaseModel):
    """Evidence-backed market insight with confidence tag and posting count."""

    category: Literal["demand", "compensation", "skills", "competition"]
    finding: str = Field(..., description="Specific quantitative and qualitative finding.")
    evidence_count: int = Field(..., ge=0, description="Exact number of postings backing this insight.")
    confidence: Literal["High", "Medium", "Low"]
    confidence_rationale: str = Field(..., description="Short explanation referencing threshold.")


class BriefRecommendations(BaseModel):
    """Actionable recruiting & job-ad recommendations for the CSM/client."""

    suggested_job_title: str
    salary_band: str
    top_skills_to_lead: list[str] = Field(default_factory=list)
    sourcing_tip: str


class RunNotes(BaseModel):
    """Audit trail of clarifications, sample size, and assumptions."""

    questions_asked: list[ClarificationQA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    search_retries_used: int = 0
    search_queries_run: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured talent market brief (output as JSON and rendered to Markdown)."""

    role: str
    location: str
    summary: str = Field(..., description="2-3 sentences summarizing the market for this role and location.")
    insights: list[BriefInsight] = Field(..., min_length=3, max_length=8)
    recommendations: BriefRecommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str = Field(..., description="One-line reason for the outlook rating.")
    metrics: AggregatedMetrics
    run_notes: RunNotes


class AgentState(TypedDict):
    """Explicit typed LangGraph StateGraph schema."""

    user_id: str
    raw_input: str
    hiring_request: HiringRequest
    require_plan_approval: bool

    clarification_assessment: Optional[ClarificationAssessment]
    clarifications: list[ClarificationQA]
    clarification_completed: bool

    search_plan: Optional[SearchPlan]
    plan_approved: bool

    postings: list[JobPosting]
    fetch_attempts: list[FetchAttempt]
    search_retry_count: int

    batch_results: Annotated[list[BatchAnalysisResult], operator.add]
    aggregated_metrics: Optional[AggregatedMetrics]

    market_brief: Optional[MarketBrief]
    brief_markdown: str
    errors: Annotated[list[str], operator.add]
