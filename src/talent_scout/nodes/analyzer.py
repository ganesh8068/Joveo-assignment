"""Step 4 nodes: Parallel batch LLM analysis (Send target) and deterministic metric aggregation."""

from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.config import COUNTRY_TO_CURRENCY, USD_PER_UNIT, invoke_structured_with_retry
from talent_scout.prompts import BATCH_ANALYSIS_SYSTEM
from talent_scout.state import (
    AgentState,
    AggregatedMetrics,
    BatchAnalysisResult,
    HiringRequest,
    JobPosting,
    PostingExtraction,
)

logger = logging.getLogger(__name__)

# Canonical alias table to merge common skill spelling variants deterministically
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre": "PostgreSQL",
    "mysql": "MySQL",
    "sql": "SQL",
    "structured query language": "SQL",
    "tsql": "T-SQL",
    "t-sql": "T-SQL",
    "pl/sql": "PL/SQL",
    "plsql": "PL/SQL",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "react.js": "React",
    "reactjs": "React",
    "node": "Node.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "power-bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "git": "Git",
    "github": "GitHub",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "pandas": "pandas",
    "numpy": "NumPy",
    "r": "R",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "go": "Go",
    "golang": "Go",
    "terraform": "Terraform",
    "linux": "Linux",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "etl": "ETL",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "statistics": "Statistics",
    "data visualization": "Data Visualization",
}


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize whitespace and merge known spelling variants into a canonical skill label."""
    cleaned = re.sub(r"\s+", " ", raw_skill.strip())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    return cleaned


def _fallback_keyword_skills(posting: JobPosting) -> list[str]:
    """Deterministic fallback skill scan if LLM batch extraction fails."""
    haystack = f"{posting.title} {posting.description}".lower()
    found: list[str] = []
    seen: set[str] = set()
    for alias, canonical in SKILL_ALIASES.items():
        if len(alias) <= 2 and alias not in {"go", "r"}:
            continue
        pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"
        if re.search(pattern, haystack) and canonical not in seen:
            seen.add(canonical)
            found.append(canonical)
    return found


def analyze_batch_node(batch_payload: dict[str, Any]) -> dict[str, Any]:
    """Analyze a single batch of postings (invoked in parallel via LangGraph Send)."""
    batch_index: int = batch_payload["batch_index"]
    total_batches: int = batch_payload["total_batches"]
    raw_postings: list[dict[str, Any]] = batch_payload["postings"]
    req_data = batch_payload["hiring_request"]
    req = req_data if isinstance(req_data, HiringRequest) else HiringRequest.model_validate(req_data)
    postings = [p if isinstance(p, JobPosting) else JobPosting.model_validate(p) for p in raw_postings]

    if not postings:
        return {
            "batch_results": [
                BatchAnalysisResult(
                    batch_index=batch_index,
                    total_batches=total_batches,
                    extractions=[],
                    qualitative_themes=[],
                )
            ]
        }

    # Compact prompt payload per posting so 40 postings easily fit within Groq context limits
    lines: list[str] = []
    for p in postings:
        snippet = p.description[:650]
        sal = (
            f"{p.salary_currency} {p.salary_min}-{p.salary_max} ({p.salary_period}, predicted={p.salary_is_predicted})"
            if p.salary_min is not None
            else "Not disclosed"
        )
        lines.append(
            f"[ID: {p.id}]\n"
            f"Title: {p.title} | Company: {p.company} | Location: {p.location} | Created: {p.created or 'N/A'}\n"
            f"Salary: {sal}\n"
            f"Description: {snippet}\n"
        )

    user_prompt = (
        f"Target Hiring Request:\n"
        f"- Role: {req.role}\n"
        f"- Location: {req.location}\n"
        f"- Seniority: {req.seniority or 'Any'}\n"
        f"- Work mode: {req.work_mode or 'Any'}\n"
        f"- Extra context: {req.extra_context or 'None'}\n\n"
        f"Batch {batch_index + 1} of {total_batches} ({len(postings)} postings):\n\n"
        + "\n---\n".join(lines)
    )

    try:
        result = invoke_structured_with_retry(
            BatchAnalysisResult,
            [
                SystemMessage(content=BATCH_ANALYSIS_SYSTEM),
                HumanMessage(content=user_prompt),
            ],
        )
        # Ensure batch metadata & per-posting skill deduplication
        cleaned_extractions: list[PostingExtraction] = []
        seen_ids: set[str] = set()
        for ext in result.extractions:
            seen_ids.add(ext.posting_id)
            deduped_skills: list[str] = []
            skill_seen: set[str] = set()
            for s in ext.skills:
                canon = canonicalize_skill(s)
                if canon and canon.lower() not in skill_seen:
                    skill_seen.add(canon.lower())
                    deduped_skills.append(canon)
            cleaned_extractions.append(
                ext.model_copy(update={"skills": deduped_skills})
            )

        # Guarantee every posting in the batch has an entry
        for p in postings:
            if p.id not in seen_ids:
                cleaned_extractions.append(
                    PostingExtraction(
                        posting_id=p.id,
                        is_relevant=True,
                        skills=_fallback_keyword_skills(p),
                    )
                )

        normalized_result = BatchAnalysisResult(
            batch_index=batch_index,
            total_batches=total_batches,
            extractions=cleaned_extractions,
            qualitative_themes=result.qualitative_themes[:4],
        )
        return {"batch_results": [normalized_result]}

    except Exception as exc:
        logger.warning("Batch %d LLM analysis failed (%s); using deterministic fallback extraction.", batch_index, exc)
        fallback_extractions = [
            PostingExtraction(
                posting_id=p.id,
                is_relevant=True,
                skills=_fallback_keyword_skills(p),
            )
            for p in postings
        ]
        return {
            "batch_results": [
                BatchAnalysisResult(
                    batch_index=batch_index,
                    total_batches=total_batches,
                    extractions=fallback_extractions,
                    qualitative_themes=[f"Batch {batch_index + 1} analyzed via deterministic keyword fallback due to LLM error."],
                )
            ],
            "errors": [f"Batch {batch_index + 1} LLM extraction fell back to keyword matching: {exc}"],
        }


def _convert_salary_to_annual_target(
    amount: float,
    period: str,
    source_currency: str,
    target_currency: str,
) -> float:
    """Convert a salary amount to annual pay in target_currency."""
    if period == "hourly":
        annual_src = amount * 2080.0
    elif period == "monthly":
        annual_src = amount * 12.0
    else:
        annual_src = amount

    src_rate = USD_PER_UNIT.get(source_currency.upper(), 1.0)
    tgt_rate = USD_PER_UNIT.get(target_currency.upper(), 1.0)
    usd_val = annual_src * src_rate
    return usd_val / tgt_rate


def _parse_iso_date(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        cleaned = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def aggregate_analysis_node(state: AgentState) -> dict[str, Any]:
    """Deterministically merge parallel batch extractions and compute exact verified metrics."""
    postings = list(state.get("postings") or [])
    batch_results = list(state.get("batch_results") or [])
    req = state["hiring_request"]
    plan = state.get("search_plan")

    target_currency = (
        req.currency
        or (COUNTRY_TO_CURRENCY.get(plan.country_code, "USD") if plan else "USD")
    ).upper()
    if target_currency not in USD_PER_UNIT:
        target_currency = "USD"

    extraction_map: dict[str, PostingExtraction] = {}
    all_themes: list[str] = []
    for br in sorted(batch_results, key=lambda b: b.batch_index):
        all_themes.extend(br.qualitative_themes)
        for ext in br.extractions:
            extraction_map[ext.posting_id] = ext

    relevant_postings: list[JobPosting] = []
    for p in postings:
        ext = extraction_map.get(p.id)
        if ext is None or ext.is_relevant:
            relevant_postings.append(p)

    # Edge case: if relevance filter dropped everything despite fetched postings, retain all with caveat
    relevance_fallback_note: list[str] = []
    if postings and not relevant_postings:
        relevant_postings = postings
        relevance_fallback_note.append(
            "Strict relevance filtering excluded all fetched postings; retained full deduplicated set with Low confidence."
        )

    # 1. Demand & volume
    now = datetime.now(timezone.utc)
    dates: list[datetime] = []
    recency = {"last_7_days": 0, "8_to_30_days": 0, "over_30_days": 0, "unknown_date": 0}
    employer_counter: Counter[str] = Counter()

    for p in relevant_postings:
        dt = _parse_iso_date(p.created)
        if dt is None:
            recency["unknown_date"] += 1
        else:
            dates.append(dt)
            age_days = (now - dt).days
            if age_days <= 7:
                recency["last_7_days"] += 1
            elif age_days <= 30:
                recency["8_to_30_days"] += 1
            else:
                recency["over_30_days"] += 1

        comp = p.company.strip()
        if comp and comp.lower() not in {"unknown", "unknown employer", "confidential"}:
            employer_counter[comp] += 1

    date_range = {
        "oldest": min(dates).strftime("%Y-%m-%d") if dates else None,
        "newest": max(dates).strftime("%Y-%m-%d") if dates else None,
    }
    top_employers = [
        {"company": comp, "count": cnt}
        for comp, cnt in employer_counter.most_common(8)
    ]

    # 2. Compensation (employer-disclosed vs predicted vs missing)
    disclosed_midpoints: list[float] = []
    predicted_midpoints: list[float] = []
    disclosed_count = 0
    predicted_only_count = 0
    missing_count = 0
    salary_notes: list[str] = list(relevance_fallback_note)
    converted_currencies: set[str] = set()
    converted_periods: set[str] = set()

    for p in relevant_postings:
        if p.salary_min is None and p.salary_max is None:
            missing_count += 1
            continue

        ext = extraction_map.get(p.id)
        period = p.salary_period
        if ext and ext.inferred_salary_period and period in {"annual", "unknown"}:
            # Trust explicit description-level period detection for edge cases (e.g., hourly contract roles)
            if ext.inferred_salary_period != period:
                period = ext.inferred_salary_period

        if period in {"hourly", "monthly"}:
            converted_periods.add(period)

        if p.salary_currency.upper() != target_currency:
            converted_currencies.add(p.salary_currency.upper())

        low = p.salary_min if p.salary_min is not None else p.salary_max
        high = p.salary_max if p.salary_max is not None else p.salary_min
        assert low is not None and high is not None
        mid_raw = (low + high) / 2.0
        annual_mid = _convert_salary_to_annual_target(mid_raw, period, p.salary_currency, target_currency)

        if p.salary_is_predicted:
            predicted_only_count += 1
            predicted_midpoints.append(annual_mid)
        else:
            disclosed_count += 1
            disclosed_midpoints.append(annual_mid)

    rel_count = len(relevant_postings)
    disclosed_share_pct = round((disclosed_count / rel_count) * 100.0, 1) if rel_count else 0.0

    if converted_periods:
        salary_notes.append(
            f"Normalized {', '.join(sorted(converted_periods))} rates to annual (hourly x 2,080; monthly x 12)."
        )
    if converted_currencies:
        salary_notes.append(
            f"Converted {', '.join(sorted(converted_currencies))} salaries to {target_currency} using static FX rates."
        )
    if predicted_only_count > 0:
        salary_notes.append(
            f"Excluded {predicted_only_count} Adzuna-predicted salary estimates from disclosed pay statistics."
        )

    salary_min = salary_p25 = salary_median = salary_p75 = salary_max = None
    if disclosed_midpoints:
        arr = np.array(disclosed_midpoints, dtype=float)
        salary_min = round(float(np.min(arr)), 2)
        salary_p25 = round(float(np.percentile(arr, 25)), 2)
        salary_median = round(float(np.percentile(arr, 50)), 2)
        salary_p75 = round(float(np.percentile(arr, 75)), 2)
        salary_max = round(float(np.max(arr)), 2)
    elif predicted_midpoints:
        salary_notes.append(
            "0 postings had employer-disclosed salaries; Adzuna algorithmic estimates exist but are not reported as employer pay."
        )

    # 3. Skills (counted at most once per relevant posting, case-insensitive merge)
    skill_posting_sets: dict[str, set[str]] = {}
    display_name_for_key: dict[str, str] = {}

    for p in relevant_postings:
        ext = extraction_map.get(p.id)
        skills_for_posting = ext.skills if ext else _fallback_keyword_skills(p)
        per_posting_keys: set[str] = set()
        for raw_skill in skills_for_posting:
            canon = canonicalize_skill(raw_skill)
            if not canon:
                continue
            key = canon.lower()
            if key in per_posting_keys:
                continue
            per_posting_keys.add(key)
            display_name_for_key.setdefault(key, canon)
            skill_posting_sets.setdefault(key, set()).add(p.id)

    sorted_skills = sorted(
        skill_posting_sets.items(),
        key=lambda kv: (-len(kv[1]), display_name_for_key[kv[0]]),
    )
    top_skills = [
        {
            "skill": display_name_for_key[key],
            "count": len(pids),
            "share_pct": round((len(pids) / rel_count) * 100.0, 1) if rel_count else 0.0,
        }
        for key, pids in sorted_skills[:20]
    ]

    # Deduplicate qualitative themes preserving order
    unique_themes: list[str] = []
    seen_themes: set[str] = set()
    for t in all_themes:
        norm_t = t.strip()
        if norm_t and norm_t.lower() not in seen_themes:
            seen_themes.add(norm_t.lower())
            unique_themes.append(norm_t)

    metrics = AggregatedMetrics(
        total_fetched=len(postings),
        relevant_count=rel_count,
        date_range=date_range,
        recency_breakdown=recency,
        top_employers=top_employers,
        currency=target_currency,
        period="annual",
        disclosed_count=disclosed_count,
        predicted_only_count=predicted_only_count,
        missing_count=missing_count,
        disclosed_share_pct=disclosed_share_pct,
        salary_min=salary_min,
        salary_p25=salary_p25,
        salary_median=salary_median,
        salary_p75=salary_p75,
        salary_max=salary_max,
        salary_notes=salary_notes,
        top_skills=top_skills,
        qualitative_themes=unique_themes[:8],
    )

    return {"aggregated_metrics": metrics}
