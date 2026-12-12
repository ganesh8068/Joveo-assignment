"""Interactive CLI runner for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from talent_scout.graph import build_graph, create_initial_state

console = Console()


def _prompt_for_interrupt(payload: dict[str, Any]) -> Any:
    """Render an interrupt payload in the terminal and collect the user's resume payload."""
    itype = payload.get("type", "clarification")
    if itype == "plan_approval":
        plan = payload.get("search_plan", {})
        console.print(
            Panel(
                json.dumps(plan, indent=2),
                title="[bold yellow]HITL Pause: Approve Search Plan[/bold yellow]",
                border_style="yellow",
            )
        )
        raw_variants = Prompt.ask(
            "Title variants (comma-separated, press Enter to keep current)",
            default=",".join(plan.get("title_variants", [])),
        )
        raw_loc = Prompt.ask(
            "Location (press Enter to keep current)",
            default=str(plan.get("location", "")),
        )
        raw_days = Prompt.ask(
            "Max days old",
            default=str(plan.get("max_days_old", 30)),
        )
        return {
            "title_variants": [v.strip() for v in raw_variants.split(",") if v.strip()],
            "location": raw_loc.strip(),
            "max_days_old": int(raw_days) if raw_days.isdigit() else plan.get("max_days_old", 30),
        }

    # Default: Step 2 clarification questions
    questions = payload.get("questions") or []
    reason = payload.get("reason") or "Additional context needed."
    console.print(
        Panel(
            f"[bold]Reason:[/bold] {reason}\n\n"
            + "\n".join(f"  {i + 1}. {q}" for i, q in enumerate(questions)),
            title="[bold cyan]HITL Pause: Clarifying Questions[/bold cyan]",
            border_style="cyan",
        )
    )
    answers: list[str] = []
    for i, q in enumerate(questions, start=1):
        ans = Prompt.ask(f"Answer {i}")
        answers.append(ans)
    return {"answers": answers}


def run_interactive(
    role: str,
    location: str,
    *,
    seniority: Optional[str] = None,
    work_mode: Optional[str] = None,
    currency: Optional[str] = None,
    user_id: str = "default_user",
    require_plan_approval: bool = False,
    save_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run the Talent Market Scout graph interactively, handling all HITL interrupts."""
    load_dotenv()
    checkpointer = MemorySaver()
    store = InMemoryStore()
    graph = build_graph(checkpointer=checkpointer, store=store)

    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = create_initial_state(
        role=role,
        location=location,
        seniority=seniority,
        work_mode=work_mode,  # type: ignore[arg-type]
        currency=currency,
        user_id=user_id,
        require_plan_approval=require_plan_approval,
    )

    console.print(f"[bold green]Starting Talent Market Scout[/bold green] (thread={thread_id})...")
    result = graph.invoke(initial_state, config=config)

    interrupts_log: list[dict[str, Any]] = []
    while "__interrupt__" in result and result["__interrupt__"]:
        intr = result["__interrupt__"][0]
        payload = intr.value if hasattr(intr, "value") else intr
        resume_val = _prompt_for_interrupt(payload)
        interrupts_log.append({"interrupt": payload, "resume": resume_val})
        result = graph.invoke(Command(resume=resume_val), config=config)

    brief = result.get("market_brief")
    md = result.get("brief_markdown", "")
    if md:
        console.print(Markdown(md))
    else:
        console.print("[red]No brief generated.[/red]")

    if save_dir and brief is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (save_dir / "brief.md").write_text(md, encoding="utf-8")
        (save_dir / "interaction.json").write_text(
            json.dumps(interrupts_log, indent=2), encoding="utf-8"
        )
        console.print(f"\n[dim]Saved outputs to {save_dir}[/dim]")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Talent Market Scout Agent from the CLI.")
    parser.add_argument("--role", required=True, help="Target job role (e.g. 'Data Analyst').")
    parser.add_argument("--location", required=True, help="Target location (e.g. 'Bangalore').")
    parser.add_argument("--seniority", default=None, help="Optional seniority (e.g. 'Senior').")
    parser.add_argument(
        "--work-mode",
        choices=["remote", "hybrid", "onsite", "any"],
        default=None,
        help="Optional work arrangement.",
    )
    parser.add_argument("--currency", default=None, help="Optional 3-letter currency code (e.g. USD, INR).")
    parser.add_argument("--user-id", default="default_user", help="User ID for LangGraph Store preferences.")
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        help="Enable second HITL pause to review/edit search plan before fetching.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional directory to save brief.json, brief.md, and interaction.json.",
    )
    args = parser.parse_args()

    run_interactive(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        user_id=args.user_id,
        require_plan_approval=args.approve_plan,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    main()
