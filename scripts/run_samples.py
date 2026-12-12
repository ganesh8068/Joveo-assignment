"""Generate the two required sample runs into samples/ using live Groq + Adzuna APIs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph import build_graph, create_initial_state

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"


def run_and_save(
    folder_name: str,
    role: str,
    location: str,
    canned_answers: list[str] | None = None,
) -> None:
    out_dir = SAMPLES_DIR / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpointer = MemorySaver()
    store = InMemoryStore()
    graph = build_graph(checkpointer=checkpointer, store=store)
    config = {"configurable": {"thread_id": f"sample-{folder_name}"}}

    initial_state = create_initial_state(role=role, location=location, user_id="sample_runner")
    print(f"\n=== Running sample: {role} in {location} ===")
    result = graph.invoke(initial_state, config=config)

    interaction: list[dict[str, Any]] = []
    if "__interrupt__" in result and result["__interrupt__"]:
        intr = result["__interrupt__"][0]
        payload = intr.value if hasattr(intr, "value") else intr
        questions = payload.get("questions") or []
        print("Agent paused with clarifying questions:")
        for q in questions:
            print(f"  - {q}")
        answers = canned_answers or ["Backend Software Engineer", "Austin, TX"]
        resume_payload = {"answers": answers[: len(questions)]}
        interaction.append({"interrupt": payload, "resume": resume_payload})
        print(f"Resuming with answers: {resume_payload['answers']}")
        result = graph.invoke(Command(resume=resume_payload), config=config)

    brief = result["market_brief"]
    md = result["brief_markdown"]

    (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "brief.md").write_text(md, encoding="utf-8")
    (out_dir / "interaction.json").write_text(json.dumps(interaction, indent=2), encoding="utf-8")
    print(f"Saved sample to {out_dir} (relevant={brief.metrics.relevant_count}, outlook={brief.hiring_outlook})")


def main() -> int:
    load_dotenv()
    get_settings.cache_clear()
    settings = get_settings()

    missing = []
    if not settings.groq_api_key:
        missing.append("GROQ_API_KEY")
    if not settings.adzuna_app_id:
        missing.append("ADZUNA_APP_ID")
    if not settings.adzuna_app_key:
        missing.append("ADZUNA_APP_KEY")
    if missing:
        print(f"ERROR: Missing required environment variables in .env: {', '.join(missing)}")
        return 1

    run_and_save(
        "01_clear_data_analyst_bangalore",
        role="Data Analyst",
        location="Bangalore",
        canned_answers=None,
    )
    run_and_save(
        "02_ambiguous_engineer_texas",
        role="Engineer",
        location="Texas",
        canned_answers=[
            "Backend Software Engineer (Python / cloud services)",
            "Austin, TX metro area",
        ],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
