"""Step 2 HITL node: Pause with interrupt() to ask 1-3 clarifying questions and resume cleanly."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from talent_scout.state import AgentState, ClarificationQA


def _normalize_answers(questions: list[str], resume_value: Any) -> list[ClarificationQA]:
    """Map diverse Command(resume=...) payload shapes into ClarificationQA records."""
    if resume_value is None:
        return [
            ClarificationQA(question=q, answer="(No answer provided; proceeding with defaults)")
            for q in questions
        ]

    if isinstance(resume_value, dict):
        if "answers" in resume_value and isinstance(resume_value["answers"], list):
            ans_list = [str(a).strip() for a in resume_value["answers"]]
            return [
                ClarificationQA(
                    question=q,
                    answer=ans_list[i] if i < len(ans_list) and ans_list[i] else "(Skipped / unclear)",
                )
                for i, q in enumerate(questions)
            ]
        if "text" in resume_value and len(questions) == 1:
            txt = str(resume_value["text"]).strip() or "(Skipped / unclear)"
            return [ClarificationQA(question=questions[0], answer=txt)]

        qas: list[ClarificationQA] = []
        for i, q in enumerate(questions):
            ans = (
                resume_value.get(q)
                or resume_value.get(str(i))
                or resume_value.get(f"q{i + 1}")
                or resume_value.get("answer")
                or ""
            )
            ans_str = str(ans).strip() or "(Skipped / unclear)"
            qas.append(ClarificationQA(question=q, answer=ans_str))
        return qas

    if isinstance(resume_value, list):
        return [
            ClarificationQA(
                question=q,
                answer=str(resume_value[i]).strip()
                if i < len(resume_value) and str(resume_value[i]).strip()
                else "(Skipped / unclear)",
            )
            for i, q in enumerate(questions)
        ]

    # Single free-text string response
    text = str(resume_value).strip() or "(Skipped / unclear)"
    if len(questions) == 1:
        return [ClarificationQA(question=questions[0], answer=text)]
    return [
        ClarificationQA(question=" | ".join(questions), answer=text),
    ]


def clarify_request_node(state: AgentState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt(), collect user answers, and merge into state."""
    assessment = state.get("clarification_assessment")
    questions = (assessment.questions if assessment else [])[:3]
    if not questions:
        questions = [
            f"Please clarify the target specialization and exact location for '{state['hiring_request'].role}'."
        ]

    payload = {
        "type": "clarification",
        "reason": assessment.reason if assessment else "Additional details needed to run an accurate search.",
        "questions": questions,
        "instructions": "Answer the questions below (plain text, list of answers, or dict) to resume.",
    }

    # Graph pauses here and returns `payload` under `__interrupt__`.
    # When resumed with Command(resume=...), `user_response` receives the resumed value.
    user_response = interrupt(payload)

    qas = _normalize_answers(questions, user_response)
    req = state["hiring_request"]

    clarification_summary = "; ".join(f"{qa.question} -> {qa.answer}" for qa in qas)
    updated_context = (
        f"{req.extra_context} | Clarifications: {clarification_summary}"
        if req.extra_context
        else f"Clarifications: {clarification_summary}"
    )

    updated_req = req.model_copy(update={"extra_context": updated_context})

    return {
        "hiring_request": updated_req,
        "clarifications": qas,
        "clarification_completed": True,
    }
