"""
ui_session.py
=============
The chat controller behind the web UI — kept separate from the Streamlit view so
it is importable and testable headless.

It wraps the *interactive* compiled graph (checkpointer + ask_user interrupt) and
manages the multi-turn lifecycle:

  * A fresh problem mints a new thread_id and invokes the graph with new_state.
  * If the agent asks a clarifying question, the graph PAUSES (interrupt); the
    next message RESUMES the same thread with ``Command(resume=<reply>)``.
  * Terminal turns (resolved/escalated) expose the reasoning trace, an action
    confirmation, and/or the handoff package for rendering.

Robustness: empty input is handled without invoking the graph, and any node error
is caught and surfaced as a message rather than crashing the chat.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from graph import build_graph
from state import new_state


@dataclass
class TurnResult:
    message: str                       # the agent's user-facing text
    interrupted: bool                  # True = waiting for the user's clarification
    status: str                        # needs_clarification | resolved | escalated | empty | error
    trace: Optional[Dict[str, Any]] = None       # hypotheses / tools / confidence / route
    confirmation: Optional[str] = None            # action confirmation chip
    package: Optional[Dict[str, Any]] = None      # handoff package on escalate
    raw_state: Dict[str, Any] = field(default_factory=dict)


def _trace(state: Dict[str, Any]) -> Dict[str, Any]:
    tools: List[Dict[str, Any]] = []
    for ev in state.get("evidence", []) or []:
        preview = json.dumps(ev.get("result"), default=str)
        if len(preview) > 600:
            preview = preview[:600] + "…"
        tools.append({
            "tool": ev.get("tool"), "args": ev.get("args"),
            "ok": ev.get("ok", True), "round": ev.get("round"), "result": preview,
        })
    return {
        "hypotheses": state.get("hypotheses", []) or [],
        "confidence": state.get("confidence"),
        "route": state.get("decision") or state.get("status"),
        "tools": tools,
        "tools_called": [s.split("(", 1)[0] for s in state.get("tools_called", []) or []],
    }


def _confirmation(state: Dict[str, Any]) -> Optional[str]:
    for a in reversed(state.get("attempted_actions", []) or []):
        if a.get("result", {}).get("ok"):
            name, svc = a.get("action"), a.get("service_id")
            label = f"{name}:{svc}" if name == "grant_access" and svc else name
            who = a.get("requester_user_id") or state.get("user_id")
            return f"{label} executed for {who}"
    res = state.get("resolution", {}) or {}
    if state.get("status") == "resolved" and res.get("type") == "instructions":
        return "Resolved with self-service steps (no action needed)"
    return None


class AgentSession:
    """One chat session for a fixed mock identity (user_id)."""

    def __init__(self, user_id: str, app=None):
        self.user_id = user_id
        # The UI always wants the interactive graph + a checkpointer.
        self.app = app or build_graph(interactive=True, checkpointer=MemorySaver())
        self.thread_id: Optional[str] = None
        self.awaiting = False

    def _config(self) -> Dict[str, Any]:
        return {"configurable": {"thread_id": self.thread_id}}

    def new_conversation(self) -> None:
        self.thread_id = None
        self.awaiting = False

    def send(self, text: str) -> TurnResult:
        text = (text or "").strip()
        if not text:
            return TurnResult(
                message="Please type a short description of your IT issue.",
                interrupted=self.awaiting, status="empty",
            )

        try:
            if self.awaiting and self.thread_id is not None:
                # Resume the paused run with the user's clarification.
                self.app.invoke(Command(resume=text), self._config())
            else:
                # A new problem: fresh thread, fresh state.
                self.thread_id = uuid.uuid4().hex
                self.app.invoke(new_state(self.user_id, text), self._config())

            snapshot = self.app.get_state(self._config())
        except Exception as exc:  # noqa: BLE001 — never crash the chat
            self.awaiting = False
            return TurnResult(message=f"Something went wrong handling that: {exc}",
                              interrupted=False, status="error")

        state = dict(snapshot.values)
        interrupted = bool(snapshot.next)  # a pending node means we're paused at ask_user

        if interrupted:
            self.awaiting = True
            question = (state.get("clarifications") or ["Could you give a bit more detail?"])[-1]
            return TurnResult(message=question, interrupted=True,
                              status="needs_clarification", trace=_trace(state), raw_state=state)

        self.awaiting = False
        return TurnResult(
            message=state.get("user_message") or "(no message produced)",
            interrupted=False,
            status=state.get("status", "unknown"),
            trace=_trace(state),
            confirmation=_confirmation(state),
            package=state.get("escalation_package") or None,
            raw_state=state,
        )
