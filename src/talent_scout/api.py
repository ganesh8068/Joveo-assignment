"""FastAPI server exposing the Talent Market Scout LangGraph workflow for the React UI."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from talent_scout.graph import build_graph, create_initial_state

load_dotenv()

checkpointer = MemorySaver()
store = InMemoryStore()
graph = build_graph(checkpointer=checkpointer, store=store)

app = FastAPI(title="Talent Market Scout API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StartRunRequest(BaseModel):
    """Payload to start a new market scout run."""

    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite", "any"]] = None
    currency: Optional[str] = None
    extra_context: Optional[str] = None
    user_id: str = "default_user"
    require_plan_approval: bool = False


class ResumeRunRequest(BaseModel):
    """Payload to resume an interrupted LangGraph thread."""

    resume: Any


class RunResponse(BaseModel):
    """Normalized run state returned to the React client."""

    thread_id: str
    status: Literal["interrupted", "completed"]
    interrupt_payload: Optional[dict[str, Any]] = None
    market_brief: Optional[dict[str, Any]] = None
    brief_markdown: str = ""
    preferences: Optional[dict[str, Any]] = None


def _read_preferences(user_id: str) -> Optional[dict[str, Any]]:
    item = store.get(("preferences", user_id), "profile")
    return dict(item.value) if item and isinstance(item.value, dict) else None


def _format_run_response(thread_id: str, user_id: str, result: dict[str, Any]) -> RunResponse:
    if "__interrupt__" in result and result["__interrupt__"]:
        intr = result["__interrupt__"][0]
        payload = intr.value if hasattr(intr, "value") else intr
        return RunResponse(
            thread_id=thread_id,
            status="interrupted",
            interrupt_payload=payload,
            preferences=_read_preferences(user_id),
        )

    brief = result.get("market_brief")
    return RunResponse(
        thread_id=thread_id,
        status="completed",
        market_brief=brief.model_dump() if brief is not None else None,
        brief_markdown=result.get("brief_markdown", ""),
        preferences=_read_preferences(user_id),
    )


# Track thread_id -> user_id for preference lookup on resume
_THREAD_USERS: dict[str, str] = {}


@app.get("/api/health")
def health_check() -> dict[str, str]:
    """Simple readiness probe."""
    return {"status": "ok"}


@app.get("/api/preferences/{user_id}")
def get_preferences(user_id: str) -> dict[str, Any]:
    """Return remembered preferences from the LangGraph Store for a user."""
    return {"user_id": user_id, "preferences": _read_preferences(user_id)}


@app.post("/api/runs", response_model=RunResponse)
def start_run(body: StartRunRequest) -> RunResponse:
    """Start a new LangGraph execution thread."""
    user_id = body.user_id.strip() or "default_user"
    thread_id = f"web-{uuid.uuid4().hex[:8]}"
    _THREAD_USERS[thread_id] = user_id

    initial_state = create_initial_state(
        role=body.role.strip(),
        location=body.location.strip(),
        seniority=body.seniority.strip() if body.seniority else None,
        work_mode=body.work_mode,
        currency=body.currency.strip().upper() if body.currency else None,
        extra_context=body.extra_context.strip() if body.extra_context else None,
        user_id=user_id,
        require_plan_approval=body.require_plan_approval,
    )
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(initial_state, config=config)
    return _format_run_response(thread_id, user_id, result)


@app.post("/api/runs/{thread_id}/resume", response_model=RunResponse)
def resume_run(thread_id: str, body: ResumeRunRequest) -> RunResponse:
    """Resume a paused LangGraph execution thread with Command(resume=...)."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    user_id = _THREAD_USERS.get(thread_id) or snapshot.values.get("user_id") or "default_user"
    result = graph.invoke(Command(resume=body.resume), config=config)
    return _format_run_response(thread_id, user_id, result)


# Serve built React static bundle when available (`frontend/dist`)
def _resolve_frontend_dist() -> Optional[Path]:
    candidates = [
        Path(os.environ["FRONTEND_DIST"]) if os.environ.get("FRONTEND_DIST") else None,
        Path(__file__).resolve().parent.parent.parent / "frontend" / "dist",
        Path.cwd() / "frontend" / "dist",
    ]
    for path in candidates:
        if path and path.is_dir():
            return path
    return None


_FRONTEND_DIST = _resolve_frontend_dist()
if _FRONTEND_DIST is not None:
    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_FRONTEND_DIST / "index.html")
