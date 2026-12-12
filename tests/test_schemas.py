"""Tests for Pydantic output models, confidence thresholds, and Markdown formatting."""

from __future__ import annotations

from talent_scout.formatters import render_brief_markdown
from talent_scout.nodes.writer import expected_confidence
from talent_scout.state import (
    AggregatedMetrics,
    BriefInsight,
    BriefRecommendations,
    ClarificationQA,
    MarketBrief,
    RunNotes,
)


def test_expected_confidence_thresholds():
    high_m = AggregatedMetrics(
        total_fetched=40,
        relevant_count=35,
        currency="USD",
        disclosed_count=12,
        disclosed_share_pct=34.3,
    )
    assert expected_confidence("demand", high_m) == ("High", 35)
    assert expected_confidence("compensation", high_m) == ("High", 12)

    med_m = AggregatedMetrics(
        total_fetched=20,
        relevant_count=15,
        currency="USD",
        disclosed_count=4,
        disclosed_share_pct=26.7,
    )
    assert expected_confidence("demand", med_m) == ("Medium", 15)
    assert expected_confidence("compensation", med_m) == ("Medium", 4)

    low_m = AggregatedMetrics(
        total_fetched=5,
        relevant_count=4,
        currency="USD",
        disclosed_count=0,
        disclosed_share_pct=0.0,
    )
    assert expected_confidence("demand", low_m) == ("Low", 4)
    assert expected_confidence("compensation", low_m) == ("Low", 0)


def test_render_brief_markdown_contains_all_required_sections():
    metrics = AggregatedMetrics(
        total_fetched=25,
        relevant_count=20,
        date_range={"oldest": "2026-11-15", "newest": "2026-12-10"},
        recency_breakdown={"last_7_days": 8, "8_to_30_days": 12, "over_30_days": 0, "unknown_date": 0},
        top_employers=[{"company": "FinTech Labs", "count": 4}],
        currency="USD",
        disclosed_count=10,
        disclosed_share_pct=50.0,
        salary_min=85000.0,
        salary_p25=95000.0,
        salary_median=110000.0,
        salary_p75=125000.0,
        salary_max=145000.0,
        top_skills=[{"skill": "SQL", "count": 18, "share_pct": 90.0}],
    )
    brief = MarketBrief(
        role="Data Analyst",
        location="Austin, TX",
        summary="Demand for Data Analysts in Austin is steady with 20 active postings.",
        insights=[
            BriefInsight(
                category="demand",
                finding="20 relevant postings across 15+ employers.",
                evidence_count=20,
                confidence="Medium",
                confidence_rationale="10-29 postings.",
            ),
            BriefInsight(
                category="compensation",
                finding="Median disclosed pay is USD 110,000.",
                evidence_count=10,
                confidence="High",
                confidence_rationale=">= 10 disclosed & >= 30%.",
            ),
            BriefInsight(
                category="skills",
                finding="SQL appears in 90% of postings.",
                evidence_count=20,
                confidence="Medium",
                confidence_rationale="10-29 postings.",
            ),
        ],
        recommendations=BriefRecommendations(
            suggested_job_title="Senior Data Analyst",
            salary_band="USD 95,000 – 125,000",
            top_skills_to_lead=["SQL", "Python", "Tableau"],
            sourcing_tip="Disclose base pay in the first paragraph.",
        ),
        hiring_outlook="Competitive",
        hiring_outlook_reason="Moderate demand with high skill overlap across employers.",
        metrics=metrics,
        run_notes=RunNotes(
            questions_asked=[ClarificationQA(question="Which city?", answer="Austin, TX")],
            postings_fetched=25,
            postings_analysed=20,
            search_retries_used=0,
        ),
    )
    md = render_brief_markdown(brief)
    assert "# Talent Market Brief: Data Analyst — Austin, TX" in md
    assert "## Executive Summary" in md
    assert "## Key Insights" in md
    assert "## Market Snapshot (Verified Numbers)" in md
    assert "| SQL | 18 | 90.0% |" in md
    assert "## Recommendations" in md
    assert "## Run Notes & Audit Trail" in md
    assert "Austin, TX" in md
