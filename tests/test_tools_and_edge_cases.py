"""Tests for Adzuna jobs tool, deduplication, salary normalization, and skill aggregation."""

from __future__ import annotations

import httpx
import pytest
import respx

from talent_scout.config import get_settings
from talent_scout.nodes.analyzer import aggregate_analysis_node, canonicalize_skill
from talent_scout.state import BatchAnalysisResult, HiringRequest, JobPosting, PostingExtraction
from talent_scout.tools.jobs_api import deduplicate_postings, normalize_adzuna_posting, search_jobs


def test_normalize_adzuna_posting_cleans_html_and_detects_hourly():
    raw = {
        "id": "12345",
        "title": "<b>Data</b> Analyst",
        "description": "Looking for SQL &amp; Python. Pay is $45/hr on W2.",
        "created": "2026-12-01T10:00:00Z",
        "salary_min": 45,
        "salary_max": 55,
        "salary_is_predicted": "0",
        "company": {"display_name": "Acme Corp"},
        "location": {"display_name": "Austin, TX"},
    }
    posting = normalize_adzuna_posting(raw, country_code="us", source_query="test")
    assert posting.title == "Data Analyst"
    assert "&amp;" not in posting.description
    assert posting.salary_period == "hourly"
    assert posting.salary_is_predicted is False
    assert posting.salary_currency == "USD"


def test_deduplicate_postings_prefers_disclosed_salary():
    p1 = JobPosting(
        id="1",
        title="Data Analyst",
        company="Acme",
        location="Bangalore",
        salary_min=None,
        salary_is_predicted=True,
        description="Short",
    )
    p2 = JobPosting(
        id="2",
        title="Data Analyst!",
        company="Acme",
        location="Bangalore",
        salary_min=1200000,
        salary_max=1500000,
        salary_is_predicted=False,
        description="Longer description with SQL and Python",
    )
    deduped = deduplicate_postings([p1, p2])
    assert len(deduped) == 1
    assert deduped[0].id == "2"


def test_search_jobs_handles_missing_credentials(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    get_settings.cache_clear()
    res = search_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
    assert res["ok"] is False
    assert "Missing ADZUNA" in res["error"]


@respx.mock
def test_search_jobs_handles_rate_limit_and_success(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    get_settings.cache_clear()

    route = respx.get("https://api.adzuna.com/v1/api/jobs/us/search/1").mock(
        side_effect=[
            httpx.Response(429, text="Rate limited"),
            httpx.Response(
                200,
                json={
                    "count": 1,
                    "results": [
                        {
                            "id": "job-1",
                            "title": "Data Analyst",
                            "description": "SQL, Python, Tableau",
                            "company": {"display_name": "DataCo"},
                            "location": {"display_name": "Austin, TX"},
                            "salary_min": 90000,
                            "salary_max": 110000,
                            "salary_is_predicted": 0,
                        }
                    ],
                },
            ),
        ]
    )
    res = search_jobs.invoke({"what": "Data Analyst", "where": "Austin", "country": "us"})
    assert route.call_count == 2
    assert res["ok"] is True
    assert len(res["postings"]) == 1
    assert res["postings"][0]["company"] == "DataCo"


@respx.mock
def test_search_jobs_handles_timeout_gracefully(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    get_settings.cache_clear()

    respx.get("https://api.adzuna.com/v1/api/jobs/us/search/1").mock(
        side_effect=httpx.ReadTimeout("Timed out")
    )
    res = search_jobs.invoke({"what": "Data Analyst", "where": "Austin", "country": "us"})
    assert res["ok"] is False
    assert "timeout" in res["error"].lower()


def test_canonicalize_and_aggregate_skills_and_mixed_salaries():
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("reactjs") == "React"
    assert canonicalize_skill("ms excel") == "Excel"

    postings = [
        JobPosting(
            id="p1",
            title="Data Analyst",
            company="Alpha",
            location="Austin, TX",
            created="2026-12-10T00:00:00Z",
            salary_min=50,
            salary_max=50,
            salary_period="hourly",
            salary_currency="USD",
            salary_is_predicted=False,
        ),  # 50 * 2080 = 104,000
        JobPosting(
            id="p2",
            title="Data Analyst",
            company="Beta",
            location="Austin, TX",
            created="2026-12-08T00:00:00Z",
            salary_min=80000,
            salary_max=100000,
            salary_period="annual",
            salary_currency="USD",
            salary_is_predicted=False,
        ),  # midpoint = 90,000
        JobPosting(
            id="p3",
            title="Data Analyst",
            company="Alpha",
            location="Austin, TX",
            created="2026-10-01T00:00:00Z",
            salary_min=120000,
            salary_max=120000,
            salary_period="annual",
            salary_currency="USD",
            salary_is_predicted=True,  # excluded from employer-disclosed stats
        ),
        JobPosting(
            id="p4",
            title="Data Analyst",
            company="Gamma",
            location="Austin, TX",
            salary_min=None,
            salary_max=None,
        ),
    ]

    batch = BatchAnalysisResult(
        batch_index=0,
        total_batches=1,
        extractions=[
            PostingExtraction(posting_id="p1", is_relevant=True, skills=["Postgres", "PostgreSQL", "SQL"]),
            PostingExtraction(posting_id="p2", is_relevant=True, skills=["SQL", "Python"]),
            PostingExtraction(posting_id="p3", is_relevant=True, skills=["SQL", "Tableau"]),
            PostingExtraction(posting_id="p4", is_relevant=False, skills=["Java"]),
        ],
    )

    state = {
        "hiring_request": HiringRequest(role="Data Analyst", location="Austin, TX", currency="USD"),
        "postings": postings,
        "batch_results": [batch],
        "search_plan": None,
    }
    out = aggregate_analysis_node(state)  # type: ignore[arg-type]
    metrics = out["aggregated_metrics"]

    assert metrics.relevant_count == 3
    assert metrics.disclosed_count == 2
    assert metrics.predicted_only_count == 1
    assert metrics.missing_count == 0
    assert metrics.disclosed_share_pct == pytest.approx(66.7, abs=0.1)
    assert metrics.salary_median == pytest.approx(97000.0, abs=1.0)
    assert metrics.top_employers[0] == {"company": "Alpha", "count": 2}

    skill_counts = {s["skill"]: s["count"] for s in metrics.top_skills}
    assert skill_counts["SQL"] == 3
    assert skill_counts["PostgreSQL"] == 1  # counted once even though Postgres+PostgreSQL appeared in p1
    assert "Java" not in skill_counts  # p4 was marked irrelevant
