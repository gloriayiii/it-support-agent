"""
nodes/escalate.py
=================
The escalate node — a clean handoff to a human, with zero re-narration for the user.

The handoff package is assembled IN CODE by reading the ConversationState. This
is deliberate: the package is essentially a serialized ConversationState plus a
couple of synthesized fields, so "the employee never repeats themselves" is a
structural guarantee, not a best-effort prompt. The LLM is allowed to write only
a 1–2 sentence human-readable summary line (optional); every load-bearing field —
who, what, evidence, hypotheses, reason, next step — comes from state.

Schema (per the design spec §3.2):
    { escalation_id, created_at, user, category, problem_summary,
      clarifications, conversation_excerpt,
      investigation: { tools_called, evidence, ranked_hypotheses },
      attempted_actions, reason_for_escalation,
      relevant_kb, relevant_tickets, recommended_next_step, confidence }
"""

from __future__ import annotations

import datetime as _dt
import uuid
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from llm_client import LLMClient
from state import ConversationState
from tools.action_tools import create_escalation
from tools.read_tools import check_policy


# --------------------------------------------------------------------------- #
# Evidence extraction (pure helpers, easy to unit-test)
# --------------------------------------------------------------------------- #
def _relevant_kb(state: ConversationState) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for ev in state.get("evidence", []):
        if ev.get("tool") != "kb_search":
            continue
        for art in ev.get("result", []) or []:
            kid = art.get("kb_id")
            if kid and kid not in seen:
                seen.add(kid)
                out.append({"kb_id": kid, "title": art.get("title")})
    return out


def _relevant_tickets(state: ConversationState) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for ev in state.get("evidence", []):
        if ev.get("tool") != "search_resolution_history":
            continue
        for t in ev.get("result", []) or []:
            tid = t.get("ticket_id")
            if tid and tid not in seen:
                seen.add(tid)
                out.append({"ticket_id": tid, "status": t.get("status"), "summary": t.get("summary")})
    return out


def _recommended_next_step(state: ConversationState) -> str:
    """Synthesize the human's next action from the route's reason + state."""
    action_info = state.get("proposed_action") or {}
    reason = (state.get("decision_reason") or "").lower()
    uc = state.get("user_context", {})

    if action_info.get("action"):
        pol = check_policy.invoke(
            {
                "action": action_info.get("action"),
                "service_id": action_info.get("service_id"),
                "requester_user_id": action_info.get("requester_user_id"),
            }
        )
        approvers = pol.get("approval_required")
        if approvers:
            return (
                f"Route to {approvers} for approval of '{action_info['action']}' on "
                f"'{action_info.get('service_id')}' (requester's manager: {uc.get('manager_id')})."
            )

    if "conflict" in reason:
        return (
            "Verify the conflicting reports with the affected users and run regional/network "
            "checks; the service status flag may be stale."
        )
    if state.get("issue_category") == "cross_system":
        return (
            "Engage platform-engineering to investigate the correlated change (and a possible "
            "rollback) and confirm impact across the team's pipelines."
        )
    if "budget" in reason:
        return "Assign to tier-2 IT for manual, in-depth investigation."
    return "Assign to tier-2 IT for manual investigation."


def build_package(state: ConversationState) -> Dict[str, Any]:
    """Assemble the handoff package from state — NOT LLM-generated."""
    uc = state.get("user_context", {})
    return {
        "escalation_id": f"ESC-{uuid.uuid4().hex[:8].upper()}",
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "user": {
            "user_id": uc.get("user_id") or state.get("user_id"),
            "name": uc.get("name"),
            "department": uc.get("team"),   # data model uses `team` for department
            "role": uc.get("title"),        # and `title` for role
            "location": uc.get("location"),
        },
        "category": state.get("issue_category"),
        "problem_summary": state.get("problem_summary") or state.get("raw_problem"),
        "clarifications": list(state.get("clarifications", [])),
        "conversation_excerpt": [state.get("raw_problem", "")] + list(state.get("clarifications", [])),
        "investigation": {
            "tools_called": list(state.get("tools_called", [])),
            "evidence": list(state.get("evidence", [])),
            "ranked_hypotheses": list(state.get("hypotheses", [])),
        },
        "attempted_actions": list(state.get("attempted_actions", [])),
        "reason_for_escalation": state.get("decision_reason", ""),
        "relevant_kb": _relevant_kb(state),
        "relevant_tickets": _relevant_tickets(state),
        "recommended_next_step": _recommended_next_step(state),
        "confidence": state.get("confidence", 0.0),
    }


# --------------------------------------------------------------------------- #
# Optional 1–2 sentence human summary (the ONLY part the LLM may write)
# --------------------------------------------------------------------------- #
class _Summary(BaseModel):
    summary: str


def _summary_line(package: Dict[str, Any], client: Optional[LLMClient]) -> str:
    if client is not None:
        import json

        facts = {k: package[k] for k in ("category", "problem_summary", "reason_for_escalation", "recommended_next_step")}
        facts["top_hypothesis"] = (package["investigation"]["ranked_hypotheses"] or [{}])[0]
        out: _Summary = client.structured(
            [
                SystemMessage(content=(
                    "Write ONE or TWO sentences summarizing this IT escalation for the human "
                    "who will pick it up. Use only the facts given; do not invent anything."
                )),
                HumanMessage(content=json.dumps(facts, default=str)),
            ],
            _Summary,
        )
        return out.summary

    # Deterministic fallback.
    user = package["user"]
    top = (package["investigation"]["ranked_hypotheses"] or [{}])[0]
    return (
        f"{package['category']} issue for {user.get('name')} ({user.get('department')}). "
        f"{package['reason_for_escalation']} "
        f"Leading hypothesis: {top.get('hypothesis', 'n/a')}. "
        f"Next: {package['recommended_next_step']}"
    )


# --------------------------------------------------------------------------- #
# Node
# --------------------------------------------------------------------------- #
def escalate_node(state: ConversationState, client: LLMClient | None = None) -> ConversationState:
    package = build_package(state)
    package["summary"] = _summary_line(package, client)

    receipt = create_escalation(package)
    package["queue"] = receipt["queue"]
    package["eta"] = receipt["eta"]

    user_message = (
        f"I've escalated this to the {receipt['queue']} team with full context — "
        f"reference {receipt['escalation_id']}. They already have your problem, everything I "
        f"checked, and my findings, so you won't need to repeat anything. "
        f"Expected first response: {receipt['eta']}."
    )

    return {
        "status": "escalated",
        "decision": "escalate",
        "escalation_package": package,
        "user_message": user_message,
    }
