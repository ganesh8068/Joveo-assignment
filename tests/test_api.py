"""Tests for the FastAPI backend serving the React UI."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from talent_scout import api as api_module
from talent_scout.nodes.writer import _BriefNarrativeDraft
from talent_scout.state import (
    BatchAnalysisResult,
    BriefInsight,
    BriefRecommendations,
    ClarificationAssessment,
    JobPosting,
    SearchPlan,
)

client = TestClient(api_module.app)


def _sample_postings(count: int = 20) -> list[dict]:
    return [
        JobPosting(
            id=f"api-job-{i}",
            title="Backend Software Engineer",
            company=f"Company {i}",
            location="Austin, TX",
            created="2026-12-10T00:00:00Z",
            description="Python, SQL, AWS",
            salary_min=130000,
            salary_max=160000,
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
        ).model_dump()
        for i in range(count)
    ]


class _StubToolModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        class _Msg:
            tool_calls = [
                {
                    "name": "search_jobs",
                    "args": {"what": "Backend Software Engineer", "where": "Austin, TX", "country": "us", "page": 1},
                }
            ]

        return _Msg()


def _stub_structured(schema, messages, temperature=0.0):
    name = schema.__name__
    if name == "ClarificationAssessment":
        return ClarificationAssessment(
            is_clear=False,
            reason="Ambiguous role and state.",
            questions=["Which engineering discipline?", "Which city in Texas?"],
            inferred_country_code="us",
            inferred_currency="USD",
        )
    if name == "SearchPlan":
        return SearchPlan(
            primary_role="Backend Software Engineer",
            title_variants=["Backend Software Engineer"],
            location="Austin, TX",
            country_code="us",
            max_days_old=30,
            target_postings=50,
        )
    if name == "BatchAnalysisResult":
        return BatchAnalysisResult(batch_index=0, total_batches=1, extractions=[], qualitative_themes=[])
    if name == "_BriefNarrativeDraft":
        return _BriefNarrativeDraft(
            summary="Steady backend demand in Austin.",
            insights=[
                BriefInsight(category="demand", finding="20 postings.", evidence_count=20, confidence="Medium", confidence_rationale="10-29"),
                BriefInsight(category="compensation", finding="Median $145k.", evidence_count=20, confidence="High", confidence_rationale=">=10 & >=30%"),
                BriefInsight(category="skills", finding="Python and SQL lead.", evidence_count=20, confidence="Medium", confidence_rationale="10-29"),
            ],
            recommendations=BriefRecommendations(
                suggested_job_title="Backend Software Engineer",
                salary_band="USD 130,000 - 160,000",
                top_skills_to_lead=["Python", "SQL", "AWS"],
                sourcing_tip="Highlight Python and cloud scale.",
            ),
            hiring_outlook="Competitive",
            hiring_outlook_reason="Active competition for backend talent.",
        )
    raise ValueError(name)


def test_health_and_spa_served():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    root = client.get("/")
    assert root.status_code == 200
    assert "Talent Market Scout Agent" in root.text


def test_api_run_pause_resume_and_store_preferences():
    fake_tool = MagicMock()
    fake_tool.name = "search_jobs"
    fake_tool.invoke.return_value = {"ok": True, "total_available": 20, "postings": _sample_postings(20), "error": None}

    with (
        patch("talent_scout.nodes.intake.invoke_structured_with_retry", side_effect=_stub_structured),
        patch("talent_scout.nodes.planner.invoke_structured_with_retry", side_effect=_stub_structured),
        patch("talent_scout.nodes.analyzer.invoke_structured_with_retry", side_effect=_stub_structured),
        patch("talent_scout.nodes.writer.invoke_structured_with_retry", side_effect=_stub_structured),
        patch("talent_scout.nodes.fetcher.build_chat_model", return_value=_StubToolModel()),
        patch("talent_scout.nodes.fetcher.search_jobs", fake_tool),
    ):
        start_resp = client.post(
            "/api/runs",
            json={"role": "Engineer", "location": "Texas", "user_id": "react_tester"},
        )
        assert start_resp.status_code == 200
        start_data = start_resp.json()
        assert start_data["status"] == "interrupted"
        assert start_data["interrupt_payload"]["type"] == "clarification"
        thread_id = start_data["thread_id"]

        resume_resp = client.post(
            f"/api/runs/{thread_id}/resume",
            json={"resume": {"answers": ["Backend Software Engineer", "Austin, TX"]}},
        )
        assert resume_resp.status_code == 200
        resumed_data = resume_resp.json()
        assert resumed_data["status"] == "completed"
        assert resumed_data["market_brief"]["metrics"]["relevant_count"] == 20
        assert resumed_data["preferences"]["currency"] == "USD"

    prefs_resp = client.get("/api/preferences/react_tester")
    assert prefs_resp.status_code == 200
    assert prefs_resp.json()["preferences"]["currency"] == "USD"


def test_api_resume_missing_thread_returns_404():
    resp = client.post("/api/runs/does-not-exist/resume", json={"resume": {"answers": ["x"]}})
    assert resp.status_code == 404
