"""
nodes/resolve.py
================
The resolve node — the agent closes the loop itself.

Two shapes of resolution:

  * Action fix (policy-auto): execute the corresponding WRITE action tool, then
    confirm to the user, factually, what was done — the confirmation is templated
    from the tool's actual result, not free-form generated, so it can't drift.
  * Instructions fix (no action): the LLM writes step-by-step guidance GROUNDED
    ONLY in the KB/evidence already gathered, citing kb_id(s). It must not invent
    steps — if the gathered material is insufficient, it says so.

By the time we are here, ``decide_node`` has already verified the action is
policy-auto. The action tools re-check policy anyway (defense in depth); if one
unexpectedly refuses, resolve fails safe and flags for escalation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from llm_client import LLMClient
from state import ConversationState
from tools.action_tools import grant_access, reset_password, retrigger_pipeline, unlock_account

_ACTION_FUNCS = {
    "reset_password": lambda req, svc: reset_password(req),
    "unlock_account": lambda req, svc: unlock_account(req),
    "grant_access": lambda req, svc: grant_access(req, svc),
    "retrigger_pipeline": lambda req, svc: retrigger_pipeline(svc or "jenkins"),
}


# --------------------------------------------------------------------------- #
# Grounded instructions (no-action path)
# --------------------------------------------------------------------------- #
class ResolutionInstructions(BaseModel):
    steps: List[str] = Field(description="Numbered, concrete steps the user can follow.")
    cited_kb_ids: List[str] = Field(
        default_factory=list, description="kb_id(s) the steps are grounded in."
    )
    note: Optional[str] = Field(
        default=None, description="State any gap if the KB doesn't fully cover the issue."
    )


_INSTRUCTIONS_SYSTEM = """You write IT self-service resolution steps. Use ONLY the \
KB excerpts and evidence provided below — do NOT invent steps, commands, or facts \
that are not supported by them. Cite the kb_id(s) you relied on. If the provided \
material does not fully cover the problem, keep the steps to what IS supported and \
state the gap in `note` (do not fill the gap with guesses)."""


def _kb_evidence(state: ConversationState) -> List[Dict[str, Any]]:
    """Pull the KB hits the diagnose loop already gathered."""
    hits: List[Dict[str, Any]] = []
    seen = set()
    for ev in state.get("evidence", []):
        if ev.get("tool") != "kb_search":
            continue
        for art in ev.get("result", []) or []:
            kid = art.get("kb_id")
            if kid and kid not in seen:
                seen.add(kid)
                hits.append({"kb_id": kid, "title": art.get("title"), "snippet": art.get("snippet")})
    return hits


def _instructions_resolution(state: ConversationState, client: Optional[LLMClient]) -> Dict[str, Any]:
    kb = _kb_evidence(state)
    proposed = state.get("proposed_resolution", "")

    if client is not None:
        import json

        instr: ResolutionInstructions = client.structured(
            [
                SystemMessage(content=_INSTRUCTIONS_SYSTEM),
                HumanMessage(
                    content=(
                        f"Problem: {state.get('raw_problem')!r}\n"
                        f"Proposed resolution (from diagnosis): {proposed!r}\n"
                        f"KB excerpts (the ONLY allowed source):\n{json.dumps(kb, indent=2)}"
                    )
                ),
            ],
            ResolutionInstructions,
        )
        steps, cited, note = instr.steps, instr.cited_kb_ids, instr.note
    else:
        # Deterministic fallback (no LLM): ground in the proposed resolution + KB ids.
        steps = [proposed] if proposed else ["Follow the referenced runbook."]
        cited = [h["kb_id"] for h in kb]
        note = None if kb else "No KB article was found for this issue."

    cite = f" (see {', '.join(cited)})" if cited else ""
    body = "\n".join(f"  {i}. {s}" for i, s in enumerate(steps, 1))
    message = f"Here's how to resolve this{cite}:\n{body}"
    if note:
        message += f"\n\nNote: {note}"
    return {
        "type": "instructions",
        "steps": steps,
        "cited_kb_ids": cited,
        "note": note,
        "message": message,
    }


# --------------------------------------------------------------------------- #
# Action confirmations (templated from the real tool result)
# --------------------------------------------------------------------------- #
def _confirm(action: str, service_id: Optional[str], result: Dict[str, Any]) -> str:
    svc = service_id or result.get("service_id") or "your account"
    if action == "reset_password":
        return (
            f"I've reset your {svc} password. Here's a one-time login link "
            f"(valid {result.get('expires_in_minutes', 60)} min): {result.get('reset_link')} — "
            "you'll be prompted to set a new password when you sign in."
        )
    if action == "unlock_account":
        return f"I've cleared the lockout on your {svc} account — please try signing in again."
    if action == "grant_access":
        had = result.get("already_had_access")
        return (
            f"You already have access to {svc}." if had
            else f"I've granted you access to {svc}. It should be available now — "
                 "sign out and back in if it doesn't show up immediately."
        )
    if action == "retrigger_pipeline":
        return f"I've re-triggered pipeline {result.get('job_id')}."
    return result.get("message", "Done.")


# --------------------------------------------------------------------------- #
# Node
# --------------------------------------------------------------------------- #
def resolve_node(state: ConversationState, client: LLMClient | None = None) -> ConversationState:
    action_info = state.get("proposed_action") or {}
    action = action_info.get("action")
    attempted: List[Dict[str, Any]] = list(state.get("attempted_actions", []))

    # --- No action required: grounded self-service instructions. ---------- #
    if not action:
        resolution = _instructions_resolution(state, client)
        return {
            "status": "resolved",
            "decision": "resolve",
            "resolution": resolution,
            "user_message": resolution["message"],
            "attempted_actions": attempted,
        }

    # --- Action required: execute the (already policy-gated) action tool. -- #
    service_id = action_info.get("service_id")
    requester = action_info.get("requester_user_id") or state.get("user_id")
    fn = _ACTION_FUNCS.get(action)

    if fn is None:
        return {
            "status": "escalated",
            "decision": "escalate",
            "decision_reason": f"no executor for action '{action}'",
            "user_message": "I couldn't complete this automatically and have flagged it for a human.",
        }

    result = fn(requester, service_id)
    attempted.append({"action": action, "service_id": service_id, "requester_user_id": requester, "result": result})

    # Defense in depth: the tool itself can refuse. If it does, fail safe.
    if not result.get("ok"):
        return {
            "status": "escalated",
            "decision": "escalate",
            "decision_reason": f"action '{action}' was refused at execution: {result.get('reason')}",
            "attempted_actions": attempted,
            "user_message": "I wasn't able to apply this fix automatically and have flagged it for a human.",
        }

    message = _confirm(action, service_id, result)
    if state.get("proposed_resolution"):
        message += f"\n\nWhat this fixes: {state['proposed_resolution']}"

    return {
        "status": "resolved",
        "decision": "resolve",
        "resolution": {"type": "action", "action": action, "service_id": service_id, "result": result},
        "attempted_actions": attempted,
        "user_message": message,
    }
