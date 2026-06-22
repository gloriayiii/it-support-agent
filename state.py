"""
state.py
========
The LangGraph graph state — the single object that flows through every node.

This mirrors the design spec (§2.3 ConversationState). It is intentionally flat
and serializable: at escalation time the whole thing can be dumped to a handoff
packet so a human picks up full context with no re-narration.

Implemented as a ``TypedDict`` with ``total=False`` because LangGraph nodes
return *partial* updates that are shallow-merged into the running state — a node
only needs to set the keys it changed.
"""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict

from langchain_core.messages import BaseMessage


class ConversationState(TypedDict, total=False):
    # --- conversation + identity ------------------------------------------ #
    messages: List[BaseMessage]        # full multi-turn dialogue history
    user_id: str                       # the requester (session-provided)
    user_context: Dict[str, Any]       # resolved user record (dept/role/access/...)

    # --- problem framing -------------------------------------------------- #
    issue_category: str                # account_login | access_request | cross_system | out_of_scope
    raw_problem: str                   # the user's original description, verbatim
    problem_summary: str               # agent's one-line normalization of the problem
    clarifications: List[str]          # follow-up Q/A gathered while narrowing down

    # --- diagnosis bookkeeping (populated by later nodes) ----------------- #
    hypotheses: List[Dict[str, Any]]   # current hypotheses + their confidence
    evidence: List[Dict[str, Any]]     # collected evidence, tagged with its source tool
    tools_called: List[str]            # which tools ran (dedupe + traceability)
    unresolved_items: List[str]        # open points not yet explained
    confidence: float                  # overall confidence in the current diagnosis
    resolution_attempts: int           # how many times a fix has been tried

    # --- control ---------------------------------------------------------- #
    status: str                        # diagnosing | needs_clarification | resolved | escalated | out_of_scope

    # --- diagnose-loop control (internal) --------------------------------- #
    diagnose_rounds: int               # tool-call rounds spent (hard-capped)
    pending_tool_calls: List[Dict[str, Any]]  # tool calls diagnose asked for, awaiting execution
    decision: str                      # resolve | escalate (proposed by diagnose, finalized by decide)
    decision_reason: str               # human-readable rationale for the route
    proposed_resolution: str           # the concrete fix the agent would apply (if resolving)
    proposed_action: Dict[str, Any]    # {action, service_id, requester_user_id} for the policy gate

    # --- outcome (resolve / escalate) ------------------------------------- #
    attempted_actions: List[Dict[str, Any]]  # write actions actually executed (with results)
    resolution: Dict[str, Any]         # what resolve did (action or grounded instructions)
    escalation_package: Dict[str, Any] # the code-assembled handoff packet
    user_message: str                  # the final message shown to the user


def new_state(user_id: str, raw_problem: str) -> ConversationState:
    """Build a fresh state for a new conversation with sensible empty defaults."""
    return ConversationState(
        messages=[],
        user_id=user_id,
        user_context={},
        issue_category="",
        raw_problem=raw_problem,
        problem_summary="",
        clarifications=[],
        hypotheses=[],
        evidence=[],
        tools_called=[],
        unresolved_items=[],
        confidence=0.0,
        resolution_attempts=0,
        status="intake",
        diagnose_rounds=0,
        pending_tool_calls=[],
        decision="",
        decision_reason="",
        proposed_resolution="",
        proposed_action={},
        attempted_actions=[],
        resolution={},
        escalation_package={},
        user_message="",
    )
