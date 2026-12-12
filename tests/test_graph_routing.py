"""Tests for LangGraph conditional routing, HITL interrupt/resume, retry cap, Send batching, and Store."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, Send

from talent_scout.config import get_settings
from talent_scout.graph import build_graph, create_initial_state, route_after_fetch
from talent_scout.nodes.writer import _BriefNarrativeDraft
from talent_scout.state import (
    BatchAnalysisResult,
    BriefInsight,
    BriefRecommendations,
    ClarificationAssessment,
    JobPosting,
    SearchPlan,
)


def _make_posting(idx: int) -> dict:
    return JobPosting(
        id=f"job-{idx}",
        title="Data Analyst",
        company=f"Company {idx}",
        location="Bangalore",
        created="2026-12-10T00:00:00Z",
        description="SQL, Python, Tableau, Power BI",
        salary_min=1000000,
        salary_max=1400000,
        salary_currency="INR",
        salary_period="annual",
        salary_is_predicted=False,
    ).model_dump()


def _fake_structured_router(clear: bool = True):
    def _fake(schema, messages, temperature=0.0):
        name = schema.__name__
        if name == "ClarificationAssessment":
            if clear:
                return ClarificationAssessment(
                    is_clear=True,
                    reason="Specific role and city.",
                    questions=[],
                    inferred_country_code="in",
                    inferred_currency="INR",
                )
            return ClarificationAssessment(
                is_clear=False,
                reason="Both role and state are broad.",
                questions=["Which engineering discipline?", "Which city in Texas?"],
                inferred_country_code="us",
                inferred_currency="USD",
            )
        if name == "SearchPlan":
            return SearchPlan(
                primary_role="Data Analyst",
                title_variants=["Data Analyst", "BI Analyst"],
                location="Bangalore",
                country_code="in",
                max_days_old=30,
                target_postings=50,
            )
        if name == "BatchAnalysisResult":
            return BatchAnalysisResult(
                batch_index=0,
                total_batches=1,
                extractions=[],
                qualitative_themes=["Strong SQL and BI demand"],
            )
        if name == "_BriefNarrativeDraft":
            return _BriefNarrativeDraft(
                summary="Active market with steady demand and clear core tooling.",
                insights=[
                    BriefInsight(
                        category="demand",
                        finding="20 relevant postings found.",
                        evidence_count=20,
                        confidence="Medium",
                        confidence_rationale="10-29 postings.",
                    ),
                    BriefInsight(
                        category="compensation",
                        finding="All 20 postings disclose INR pay.",
                        evidence_count=20,
                        confidence="High",
                        confidence_rationale=">= 10 disclosed & >= 30%.",
                    ),
                    BriefInsight(
                        category="skills",
                        finding="SQL and Python lead.",
                        evidence_count=20,
                        confidence="Medium",
                        confidence_rationale="10-29 postings.",
                    ),
                ],
                recommendations=BriefRecommendations(
                    suggested_job_title="Data Analyst",
                    salary_band="INR 1,000,000 – 1,400,000",
                    top_skills_to_lead=["SQL", "Python", "Tableau"],
                    sourcing_tip="Highlight analytics stack.",
                ),
                hiring_outlook="Competitive",
                hiring_outlook_reason="Multiple employers seeking the same SQL/BI profile.",
            )
        raise ValueError(f"Unexpected schema: {name}")

    return _fake


class _FakeToolModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        class _Msg:
            tool_calls = [
                {
                    "name": "search_jobs",
                    "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1},
                }
            ]

        return _Msg()


def _fake_search_tool(payload: dict) -> MagicMock:
    mock_tool = MagicMock()
    mock_tool.name = "search_jobs"
    mock_tool.invoke.return_value = payload
    return mock_tool


def test_clear_request_skips_clarify_and_completes():
    postings_20 = [_make_posting(i) for i in range(20)]
    fake_tool = _fake_search_tool({"ok": True, "total_available": 20, "postings": postings_20, "error": None})

    with (
        patch("talent_scout.nodes.intake.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.planner.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.analyzer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.writer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.fetcher.build_chat_model", return_value=_FakeToolModel()),
        patch("talent_scout.nodes.fetcher.search_jobs", fake_tool),
    ):
        graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
        state = create_initial_state(role="Data Analyst", location="Bangalore")
        out = graph.invoke(state, config={"configurable": {"thread_id": "t-clear"}})

    assert "__interrupt__" not in out
    assert out["market_brief"] is not None
    assert out["market_brief"].metrics.relevant_count == 20
    assert out["market_brief"].run_notes.questions_asked == []


def test_ambiguous_request_pauses_and_resumes_with_command():
    postings_20 = [_make_posting(i) for i in range(20)]
    fake_tool = _fake_search_tool({"ok": True, "total_available": 20, "postings": postings_20, "error": None})

    with (
        patch("talent_scout.nodes.intake.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=False)),
        patch("talent_scout.nodes.planner.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=False)),
        patch("talent_scout.nodes.analyzer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=False)),
        patch("talent_scout.nodes.writer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=False)),
        patch("talent_scout.nodes.fetcher.build_chat_model", return_value=_FakeToolModel()),
        patch("talent_scout.nodes.fetcher.search_jobs", fake_tool),
    ):
        graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
        state = create_initial_state(role="Engineer", location="Texas")
        config = {"configurable": {"thread_id": "t-ambig"}}

        paused = graph.invoke(state, config=config)
        assert "__interrupt__" in paused
        intr_payload = paused["__interrupt__"][0].value
        assert intr_payload["type"] == "clarification"
        assert len(intr_payload["questions"]) == 2

        resumed = graph.invoke(
            Command(resume={"answers": ["Backend Software Engineer", "Austin, TX"]}),
            config=config,
        )

    assert "__interrupt__" not in resumed
    brief = resumed["market_brief"]
    assert brief is not None
    assert len(brief.run_notes.questions_asked) == 2
    assert brief.run_notes.questions_asked[0].answer == "Backend Software Engineer"


def test_vague_clarification_answer_and_plan_approval_pause():
    postings_20 = [_make_posting(i) for i in range(20)]
    fake_tool = _fake_search_tool({"ok": True, "total_available": 20, "postings": postings_20, "error": None})

    with (
        patch("talent_scout.nodes.intake.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=False)),
        patch("talent_scout.nodes.planner.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=False)),
        patch("talent_scout.nodes.analyzer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=False)),
        patch("talent_scout.nodes.writer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=False)),
        patch("talent_scout.nodes.fetcher.build_chat_model", return_value=_FakeToolModel()),
        patch("talent_scout.nodes.fetcher.search_jobs", fake_tool),
    ):
        graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
        state = create_initial_state(role="Engineer", location="Texas", require_plan_approval=True)
        config = {"configurable": {"thread_id": "t-vague-plan"}}

        pause1 = graph.invoke(state, config=config)
        assert pause1["__interrupt__"][0].value["type"] == "clarification"

        # User gives a vague free-text answer -> should NOT crash or loop
        pause2 = graph.invoke(Command(resume="not sure, whatever is common"), config=config)
        assert pause2["__interrupt__"][0].value["type"] == "plan_approval"

        final = graph.invoke(Command(resume={"location": "Dallas, TX", "max_days_old": 45}), config=config)

    assert final["search_plan"].location == "Dallas, TX"
    assert final["search_plan"].max_days_old == 45
    assert final["market_brief"] is not None


def test_broaden_retry_caps_at_two_and_continues_with_few_postings():
    few_postings = [_make_posting(1), _make_posting(2)]  # < min_postings_threshold (15)
    fake_tool = _fake_search_tool({"ok": True, "total_available": 2, "postings": few_postings, "error": None})

    with (
        patch("talent_scout.nodes.intake.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.planner.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.analyzer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.writer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.fetcher.build_chat_model", return_value=_FakeToolModel()),
        patch("talent_scout.nodes.fetcher.search_jobs", fake_tool),
    ):
        graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
        state = create_initial_state(role="Quantum Compiler Architect", location="Fargo")
        out = graph.invoke(state, config={"configurable": {"thread_id": "t-retry"}})

    assert out["search_retry_count"] == 2
    assert len(out["fetch_attempts"]) == 3  # 1 initial + 2 retries
    assert out["market_brief"] is not None
    assert out["market_brief"].run_notes.search_retries_used == 2


def test_route_after_fetch_fans_out_send_for_over_200_postings(monkeypatch):
    monkeypatch.setenv("BATCH_SIZE", "40")
    get_settings.cache_clear()
    many_postings = [JobPosting.model_validate(_make_posting(i)) for i in range(210)]
    state = create_initial_state(role="Data Analyst", location="Bangalore")
    state["postings"] = many_postings
    state["search_retry_count"] = 0

    routed = route_after_fetch(state)
    assert isinstance(routed, list)
    assert len(routed) == 6  # ceil(210 / 40) = 6 parallel Send branches
    assert all(isinstance(s, Send) and s.node == "analyze_batch" for s in routed)


def test_store_remembers_currency_preference_across_runs():
    postings_20 = [_make_posting(i) for i in range(20)]
    fake_tool = _fake_search_tool({"ok": True, "total_available": 20, "postings": postings_20, "error": None})
    store = InMemoryStore()

    with (
        patch("talent_scout.nodes.intake.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.planner.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.analyzer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.writer.invoke_structured_with_retry", side_effect=_fake_structured_router(clear=True)),
        patch("talent_scout.nodes.fetcher.build_chat_model", return_value=_FakeToolModel()),
        patch("talent_scout.nodes.fetcher.search_jobs", fake_tool),
    ):
        graph = build_graph(checkpointer=MemorySaver(), store=store)

        # Run 1: user specifies EUR explicitly
        s1 = create_initial_state(role="Data Analyst", location="Berlin", currency="EUR", user_id="csm_alice")
        out1 = graph.invoke(s1, config={"configurable": {"thread_id": "t-store-1"}})
        assert out1["market_brief"].metrics.currency == "EUR"

        # Run 2: user omits currency, Store should supply EUR from Run 1
        s2 = create_initial_state(role="Data Analyst", location="Bangalore", currency=None, user_id="csm_alice")
        out2 = graph.invoke(s2, config={"configurable": {"thread_id": "t-store-2"}})
        assert out2["hiring_request"].currency == "EUR"
