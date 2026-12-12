"""Adzuna Jobs API tool, normalization, rate-limit handling, and deduplication."""

from __future__ import annotations

import html
import logging
import re
import time
from typing import Any, Optional

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from talent_scout.config import COUNTRY_TO_CURRENCY, get_settings
from talent_scout.state import JobPosting

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_HOURLY_RE = re.compile(r"(\bper\s+hour\b|\bhourly\b|/\s*hr\b|\bp\.?h\.?\b)", re.IGNORECASE)
_MONTHLY_RE = re.compile(r"(\bper\s+month\b|\bmonthly\b|/\s*mo\b|\bp\.?m\.?\b)", re.IGNORECASE)


def _clean_text(value: Optional[str]) -> str:
    if not value:
        return ""
    text = html.unescape(value)
    text = _TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def _detect_salary_period(
    salary_min: Optional[float],
    salary_max: Optional[float],
    country_code: str,
    title: str,
    description: str,
) -> str:
    """Infer whether numeric salary bounds represent hourly, monthly, or annual pay."""
    if salary_min is None and salary_max is None:
        return "unknown"

    sample = f"{title} {description}"
    if _HOURLY_RE.search(sample):
        # Sanity check: only treat as hourly if numbers are plausibly hourly (< 500 USD-eq)
        val = salary_max or salary_min or 0.0
        if country_code == "in" and val < 15000:
            return "hourly"
        if country_code != "in" and val < 500:
            return "hourly"

    if _MONTHLY_RE.search(sample):
        val = salary_max or salary_min or 0.0
        if country_code == "in" and val < 600000:
            return "monthly"
        if country_code != "in" and val < 30000:
            return "monthly"

    # Numeric magnitude heuristic when text omits period
    ref_val = salary_max or salary_min or 0.0
    if country_code != "in" and 5.0 <= ref_val <= 250.0:
        return "hourly"
    return "annual"


def normalize_adzuna_posting(
    raw: dict[str, Any],
    country_code: str = "us",
    source_query: str = "",
) -> JobPosting:
    """Convert a raw Adzuna JSON result item into a validated JobPosting."""
    code = country_code.lower()
    currency = COUNTRY_TO_CURRENCY.get(code, "USD")

    title = _clean_text(raw.get("title")) or "Untitled Role"
    description = _clean_text(raw.get("description"))
    company_obj = raw.get("company") or {}
    company = _clean_text(company_obj.get("display_name")) or "Unknown Employer"
    location_obj = raw.get("location") or {}
    location = _clean_text(location_obj.get("display_name")) or code.upper()
    category_obj = raw.get("category") or {}
    category = _clean_text(category_obj.get("label")) or None

    raw_min = raw.get("salary_min")
    raw_max = raw.get("salary_max")
    salary_min = float(raw_min) if isinstance(raw_min, (int, float)) else None
    salary_max = float(raw_max) if isinstance(raw_max, (int, float)) else None

    if salary_min is not None and salary_max is None:
        salary_max = salary_min
    elif salary_max is not None and salary_min is None:
        salary_min = salary_max

    predicted_raw = raw.get("salary_is_predicted", 0)
    salary_is_predicted = str(predicted_raw).strip().lower() in {"1", "true", "yes"}

    period = _detect_salary_period(salary_min, salary_max, code, title, description)

    return JobPosting(
        id=str(raw.get("id") or f"{company}:{title}:{location}"),
        title=title,
        company=company,
        location=location,
        country_code=code,
        created=raw.get("created"),
        description=description,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=currency,
        salary_period=period,  # type: ignore[arg-type]
        salary_is_predicted=salary_is_predicted,
        contract_type=raw.get("contract_type"),
        category=category,
        redirect_url=raw.get("redirect_url"),
        source_query=source_query,
    )


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Deduplicate postings by ID first, then by normalized (title, company, location)."""
    by_id: dict[str, JobPosting] = {}
    for p in postings:
        existing = by_id.get(p.id)
        if existing is None or (len(p.description) > len(existing.description)):
            by_id[p.id] = p

    seen_keys: dict[tuple[str, str, str], JobPosting] = {}
    for p in by_id.values():
        key = (
            re.sub(r"\W+", " ", p.title.lower()).strip(),
            re.sub(r"\W+", " ", p.company.lower()).strip(),
            re.sub(r"\W+", " ", p.location.lower()).strip(),
        )
        existing = seen_keys.get(key)
        if existing is None:
            seen_keys[key] = p
        else:
            # Prefer posting with disclosed (non-predicted) salary or richer description
            existing_score = (
                int(existing.salary_min is not None and not existing.salary_is_predicted) * 2,
                len(existing.description),
            )
            new_score = (
                int(p.salary_min is not None and not p.salary_is_predicted) * 2,
                len(p.description),
            )
            if new_score > existing_score:
                seen_keys[key] = p

    return list(seen_keys.values())


class SearchJobsInput(BaseModel):
    """Input schema for the Adzuna job search tool."""

    what: str = Field(..., description="Job title or search keywords, e.g. 'Data Analyst'.")
    where: str = Field(
        default="",
        description="City, state, or region (e.g. 'Bangalore', 'Austin, TX'). Empty string searches nationwide.",
    )
    country: str = Field(
        default="us",
        description="2-letter Adzuna country code (us, in, gb, ca, au, de, fr, nl, sg, etc.).",
    )
    page: int = Field(default=1, ge=1, le=20, description="1-indexed results page.")
    results_per_page: int = Field(default=50, ge=1, le=50, description="Number of results per page (max 50).")
    max_days_old: int = Field(default=30, ge=1, le=180, description="Maximum posting age in days.")
    full_time: Optional[bool] = Field(default=None, description="If True, restrict to full-time positions.")


@tool("search_jobs", args_schema=SearchJobsInput)
def search_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int = 30,
    full_time: Optional[bool] = None,
) -> dict[str, Any]:
    """Query the Adzuna Jobs API for real job postings matching title, location, and recency.

    Handles timeouts, rate limits (HTTP 429), and transient 5xx responses gracefully.
    """
    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return {
            "ok": False,
            "query": {"what": what, "where": where, "country": country, "page": page},
            "total_available": 0,
            "postings": [],
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
        }

    code = country.lower().strip()
    if code not in COUNTRY_TO_CURRENCY:
        return {
            "ok": False,
            "query": {"what": what, "where": where, "country": code, "page": page},
            "total_available": 0,
            "postings": [],
            "error": f"Unsupported Adzuna country code '{code}'. Supported: {sorted(COUNTRY_TO_CURRENCY.keys())}",
        }

    url = f"{ADZUNA_BASE_URL}/{code}/search/{page}"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": what.strip(),
        "results_per_page": min(max(results_per_page, 1), 50),
        "max_days_old": min(max(max_days_old, 1), 180),
        "content-type": "application/json",
    }
    if where and where.strip() and where.strip().lower() not in {"remote", "anywhere", "all"}:
        params["where"] = where.strip()
    if full_time is True:
        params["full_time"] = 1

    query_label = f"{what} | {where or code.upper()} ({code}, p{page}, {max_days_old}d)"
    last_error: Optional[str] = None

    for attempt in range(3):
        try:
            with httpx.Client(timeout=settings.api_timeout_seconds) as client:
                resp = client.get(url, params=params)

            if resp.status_code == 429:
                wait_s = 1.5 * (attempt + 1)
                logger.warning("Adzuna rate limit (429) on %s; retrying in %.1fs", query_label, wait_s)
                last_error = f"Adzuna API rate limit (HTTP 429) on query '{query_label}'."
                time.sleep(wait_s)
                continue

            if resp.status_code >= 500:
                wait_s = 1.0 * (attempt + 1)
                last_error = f"Adzuna server error (HTTP {resp.status_code}) on query '{query_label}'."
                time.sleep(wait_s)
                continue

            if resp.status_code >= 400:
                return {
                    "ok": False,
                    "query": {"what": what, "where": where, "country": code, "page": page},
                    "total_available": 0,
                    "postings": [],
                    "error": f"Adzuna API error HTTP {resp.status_code}: {resp.text[:250]}",
                }

            payload = resp.json()
            raw_results = payload.get("results") or []
            normalized = [
                normalize_adzuna_posting(item, country_code=code, source_query=query_label).model_dump()
                for item in raw_results
            ]
            return {
                "ok": True,
                "query": {
                    "what": what,
                    "where": where,
                    "country": code,
                    "page": page,
                    "max_days_old": max_days_old,
                },
                "total_available": int(payload.get("count") or len(normalized)),
                "postings": normalized,
                "error": None,
            }

        except httpx.TimeoutException:
            last_error = f"Adzuna API timeout after {settings.api_timeout_seconds}s for '{query_label}'."
            time.sleep(1.0 * (attempt + 1))
        except httpx.RequestError as exc:
            last_error = f"Network error calling Adzuna API for '{query_label}': {exc}"
            time.sleep(1.0 * (attempt + 1))
        except ValueError as exc:
            return {
                "ok": False,
                "query": {"what": what, "where": where, "country": code, "page": page},
                "total_available": 0,
                "postings": [],
                "error": f"Malformed JSON from Adzuna API: {exc}",
            }

    return {
        "ok": False,
        "query": {"what": what, "where": where, "country": code, "page": page},
        "total_available": 0,
        "postings": [],
        "error": last_error or "Unknown Adzuna API failure.",
    }
