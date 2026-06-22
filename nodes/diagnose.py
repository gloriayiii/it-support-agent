"""
nodes/diagnose.py
=================
The diagnose loop — the core of the agent.

Three nodes cooperate in a LangGraph cycle:

    diagnose ──(call_tools)──> tools ──> diagnose ... ──(decide)──> decide

  * ``diagnose_node`` — one reasoning step. The LLM, given the problem and the
    evidence so far, emits a STRICT structured step: a thought, a ranked set of
    hypotheses with confidences, and EITHER a set of tool calls to run OR a final
    decision (resolve | escalate) with a rationale.
  * ``tools_node`` — executes the requested read-only tool calls, tags each
    result as evidence, dedupes against what was already called, and turns tool
    failures/empty results into evidence rather than letting the model guess.
  * ``decide_node`` — the AUTHORITY GATE. The LLM only *proposes*; this node is
    the final word. Before any RESOLVE involving an action, it calls
    ``check_policy`` and overrides to ESCALATE if the action is not policy-auto.

Design choice — why structured output + a hand-written tool node instead of
``bind_tools`` + the prebuilt ``ToolNode``: the spec requires a structured
per-round schema (thought / ranked hypotheses / confidence / decision), which is
exactly what native tool-calling's free-form assistant message does NOT give us
reliably. Structured output yields trustworthy per-round bookkeeping; the custom
tool node gives us the evidence-tagging, anti-redundancy, and
failure-as-evidence hooks the prebuilt node doesn't expose. The custom node
still fills the "tool node executes the calls" role in the diagram.
"""

from __future__ import annotations

import datetime as _dt
import json
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import data_loader
from llm_client import LLMClient
from state import ConversationState
from tools.read_tools import (
    check_policy,
    check_system_status,
    kb_search,
    lookup_user,
    search_resolution_history,
)

# Hard cap on tool-call rounds. Exceed it -> forced escalation.
MAX_ROUNDS = 6
# Confidence floor for RESOLVE (also enforced in code, not just by the prompt).
RESOLVE_CONFIDENCE = 0.7


def _derive_high_risk_grant_services() -> set:
    """Services whose grant_access is NOT auto (requires_approval / manual) per
    policy.json — derived, not hardcoded, so the guard tracks the policy data."""
    out = set()
    for action in data_loader.load_policy().get("actions", []):
        if action.get("action") != "grant_access":
            continue
        for rule in action.get("rules", []):
            if rule.get("authorization", "auto") != "auto":
                sid = rule.get("match", {}).get("service_id")
                if sid:
                    out.add(sid)
    return out


# Access to these services can never be auto-granted (e.g. {"snowflake_prod"}).
HIGH_RISK_GRANT_SERVICES = _derive_high_risk_grant_services()

# Read-only tool registry the tool node can dispatch to (by name).
_TOOL_FUNCS = {
    "kb_search": kb_search,
    "check_system_status": check_system_status,
    "lookup_user": lookup_user,
    "search_resolution_history": search_resolution_history,
    "check_policy": check_policy,
}


# --------------------------------------------------------------------------- #
# Structured per-round output (the prompt's contract).
# --------------------------------------------------------------------------- #
class HypothesisItem(BaseModel):
    hypothesis: str
    confidence: float = Field(ge=0.0, le=1.0)


class ToolCall(BaseModel):
    """A single read-only tool call. Only the fields relevant to ``tool`` are used."""

    tool: str = Field(description="One of: kb_search, check_system_status, lookup_user, "
                                  "search_resolution_history, check_policy")
    query: Optional[str] = None
    category: Optional[str] = None
    service_id: Optional[str] = None
    user_id: Optional[str] = None
    action: Optional[str] = None
    requester_user_id: Optional[str] = None


class DiagnoseStep(BaseModel):
    """Exactly one reasoning step. STRICT — no prose outside these fields."""

    thought: str
    hypothesis_being_tested: str
    hypotheses: List[HypothesisItem] = Field(
        default_factory=list, description="All current hypotheses, ranked most→least likely."
    )
    action: str = Field(description='Either "call_tools" or "decide".')
    tool_calls: List[ToolCall] = Field(default_factory=list)
    decision: Optional[str] = Field(
        default=None, description='When action="decide": "resolve" or "escalate".'
    )
    proposed_resolution: Optional[str] = None
    # When a RESOLVE needs a write action, name it so the policy gate can check it.
    proposed_action: Optional[str] = Field(
        default=None, description="e.g. reset_password | grant_access | retrigger_pipeline."
    )
    action_service_id: Optional[str] = None
    action_requester_user_id: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #
_DIAGNOSE_SYSTEM = """You are the diagnosis stage of an IT support agent. You \
investigate one employee's IT problem using read-only tools, then decide whether \
the agent can RESOLVE it or must ESCALATE to a human. Work carefully and never \
fabricate facts or fixes.

Each turn, output ONE structured step with these fields and nothing else:
  thought                  – brief reasoning for this step
  hypothesis_being_tested  – the single hypothesis this step targets
  hypotheses               – ALL current hypotheses, ranked, each with a confidence 0–1
  action                   – "call_tools" to gather evidence, or "decide" to conclude
  tool_calls               – when action="call_tools": the tools to run this turn
  decision                 – when action="decide": "resolve" or "escalate"
  proposed_resolution      – the concrete fix you would apply (if resolving)
proposed_action            – name the write action whenever one is central to your
                             decision (reset_password, grant_access, retrigger_pipeline):
                             both when you RESOLVE via it AND when you ESCALATE because it
                             is not yours to authorize — so the policy gate can verify it.
                             Only these three are policy-gated actions; if the real fix is
                             some OTHER action with no automated path, leave this null and
                             escalate (criterion 3, not an authority check). Else null.
  action_service_id        – the service the action targets (e.g. okta, grafana, snowflake_prod)
  action_requester_user_id – the user the action is for
  confidence               – your overall confidence 0–1 in the current best hypothesis
  rationale                – why you chose this action/decision

READ-ONLY TOOLS (use only these; gather evidence before concluding):
  kb_search(query, category?)                       – runbooks/FAQ for known fixes
  check_system_status(service_id?)                  – service health, known issues, recent changes
  lookup_user(user_id)                              – user's dept/role/team/access/manager
  search_resolution_history(query?, category?, service_id?) – similar past tickets (incl. open ones)
  check_policy(action, service_id?, requester_user_id?)     – is an action auto/approval/manual

DECISION CRITERIA — apply explicitly:
  RESOLVE only if ALL hold:
    • confidence >= 0.7, AND
    • a concrete, documented fix exists, AND
    • either no action is needed OR the required action is policy-auto.
  ESCALATE if ANY hold:
    1. an action is required that policy does NOT auto-authorize (authority limit)
    2. confidence stays low after reasonable investigation
    3. no relevant KB AND the issue is novel/complex (do NOT invent a fix)
    4. data conflicts cannot be resolved
    5. the issue is security-sensitive
    6. repeated resolution attempts have failed
  Otherwise CONTINUE investigating (action="call_tools").

EDGE CASES:
  • Missing KB: if kb_search returns nothing relevant, do NOT invent steps — that
    is grounds to escalate a novel/complex issue.
  • Conflict: if check_system_status says a service is "operational" but
    resolution_history shows recent matching first-hand reports, SURFACE the
    conflict, weight the recent reports more heavily, and lean cautious (usually
    escalate, flagging the conflict).
  • Correlation (cross_system): inspect change_log + service status + the user's
    team TOGETHER before concluding — a degraded dependency plus a recent change
    plus the user's team is a correlation, not a coincidence.

EFFICIENCY:
  • Never request a tool call you have already made with the same arguments — the
    already-called tools are listed for you each turn.
  • Treat a tool error or empty result as evidence: try an alternative source; if
    information stays insufficient, escalate rather than guess.
"""


def _context_block(state: ConversationState) -> str:
    """The opening human turn: who is asking and what the problem is."""
    uc = state.get("user_context", {})
    return (
        f"Today is {_dt.date.today().isoformat()}.\n"
        f"Issue category (from intake): {state.get('issue_category')}\n"
        f"Problem: {state.get('raw_problem')!r}\n"
        f"Summary: {state.get('problem_summary')!r}\n"
        f"Requester user_context: {json.dumps(uc, default=str)}\n"
        "Begin diagnosis."
    )


def _tool_args(call: ToolCall) -> Dict[str, Any]:
    """Map a structured ToolCall to the concrete kwargs its tool accepts."""
    by_tool: Dict[str, List[str]] = {
        "kb_search": ["query", "category"],
        "check_system_status": ["service_id"],
        "lookup_user": ["user_id"],
        "search_resolution_history": ["query", "category", "service_id"],
        "check_policy": ["action", "service_id", "requester_user_id"],
    }
    fields = by_tool.get(call.tool, [])
    return {f: getattr(call, f) for f in fields if getattr(call, f) is not None}


def _sig(tool: str, args: Dict[str, Any]) -> str:
    """A stable signature for anti-redundancy (same tool + same args == duplicate)."""
    return f"{tool}({json.dumps(args, sort_keys=True, default=str)})"


# --------------------------------------------------------------------------- #
# Node 1: diagnose — one reasoning step
# --------------------------------------------------------------------------- #
def diagnose_node(
    state: ConversationState,
    client: LLMClient | None = None,
) -> ConversationState:
    client = client or _get_diagnose_client()
    rounds = state.get("diagnose_rounds", 0)

    # Seed the conversation on the first entry; otherwise continue it.
    messages = list(state.get("messages") or [])
    seeded: List[Any] = []
    if not messages:
        seeded = [SystemMessage(content=_DIAGNOSE_SYSTEM), HumanMessage(content=_context_block(state))]
        messages = seeded

    step: DiagnoseStep = client.structured(messages, DiagnoseStep)

    # Persist the step as an assistant turn so the next round has continuity.
    ai = AIMessage(content=step.model_dump_json())
    new_messages = seeded + [ai] if seeded else [ai]

    update: ConversationState = {
        "messages": (list(state.get("messages") or []) + new_messages),
        "hypotheses": [h.model_dump() for h in step.hypotheses],
        "confidence": step.confidence,
    }

    wants_tools = step.action == "call_tools" and step.tool_calls
    over_budget = rounds >= MAX_ROUNDS

    if wants_tools and not over_budget:
        pending = []
        for c in step.tool_calls:
            if c.tool in _TOOL_FUNCS:
                pending.append({"tool": c.tool, "args": _tool_args(c)})
        update["pending_tool_calls"] = pending
        update["diagnose_rounds"] = rounds + 1
        update["status"] = "calling_tools"
        return update

    # Either the model decided, or we've hit the investigation budget.
    if over_budget and step.action != "decide":
        update["decision"] = "escalate"
        update["decision_reason"] = (
            f"investigation budget exhausted ({MAX_ROUNDS} tool-call rounds)"
        )
        update["proposed_resolution"] = ""
        update["proposed_action"] = {}
    else:
        update["decision"] = step.decision or "escalate"
        update["decision_reason"] = step.rationale
        update["proposed_resolution"] = step.proposed_resolution or ""
        update["proposed_action"] = (
            {
                "action": step.proposed_action,
                "service_id": step.action_service_id,
                "requester_user_id": step.action_requester_user_id
                or state.get("user_id"),
            }
            if step.proposed_action
            else {}
        )
    update["status"] = "deciding"
    return update


# --------------------------------------------------------------------------- #
# Node 2: tools — execute the requested calls (dedupe, tag, fail-safe)
# --------------------------------------------------------------------------- #
def tools_node(state: ConversationState) -> ConversationState:
    pending = state.get("pending_tool_calls", []) or []
    evidence = list(state.get("evidence", []))
    tools_called = list(state.get("tools_called", []))
    called_sigs = set(tools_called)
    rounds = state.get("diagnose_rounds", 0)

    observations: List[str] = []
    for call in pending:
        tool, args = call["tool"], call.get("args", {})
        sig = _sig(tool, args)

        # Anti-redundancy: never run the same tool+args twice.
        if sig in called_sigs:
            observations.append(f"- {sig}: SKIPPED (already retrieved — see earlier evidence).")
            continue

        fn = _TOOL_FUNCS.get(tool)
        if fn is None:
            observations.append(f"- {tool}: ERROR unknown tool.")
            continue

        # Tool failure / empty result is captured as evidence, not a crash.
        try:
            result = fn.invoke(args)
            ok = not (result in ([], {}, None) or (isinstance(result, dict) and "error" in result))
        except Exception as exc:  # noqa: BLE001 — any tool failure becomes evidence
            result, ok = {"error": str(exc)}, False

        evidence.append({"round": rounds, "tool": tool, "args": args, "result": result, "ok": ok})
        tools_called.append(sig)
        called_sigs.add(sig)
        tag = "" if ok else "  [EMPTY/ERROR — consider an alternative source or escalate]"
        observations.append(f"- {sig} ->{tag}\n  {json.dumps(result, default=str)[:1200]}")

    obs_message = HumanMessage(
        content=(
            f"OBSERVATIONS (round {rounds}):\n" + "\n".join(observations)
            + "\n\nAlready called: " + json.dumps(tools_called)
            + f"\nRounds used: {rounds}/{MAX_ROUNDS}. "
            "Continue investigating a NEW hypothesis, or decide (resolve/escalate)."
        )
    )

    return {
        "messages": list(state.get("messages", [])) + [obs_message],
        "evidence": evidence,
        "tools_called": tools_called,
        "pending_tool_calls": [],
    }

# --------------------------------------------------------------------------- #
# Node 3: decide — the AUTHORITY GATE (code is the final word)
# --------------------------------------------------------------------------- #
def _verify_action_policy(
    action_info: Dict[str, Any],
    state: ConversationState,
    evidence: List[Dict[str, Any]],
) -> Dict[str, Any]:
    pol_args = {
        "action": action_info.get("action"),
        "service_id": action_info.get("service_id"),
        "requester_user_id": action_info.get("requester_user_id"),
    }
    pol = check_policy.invoke(pol_args)
    sig = _sig("check_policy", pol_args)
    if sig not in set(state.get("tools_called", [])):
        evidence.append(
            {"round": "decide", "tool": "check_policy", "args": pol_args, "result": pol, "ok": True}
        )
    return pol


def _resolve_target_high_risk_service(
    state: ConversationState,
    action_info: Dict[str, Any],
) -> Optional[str]:
    """The high-risk service the RESOLVE actually TARGETS, or None.

    Crucially this looks only at what the resolution is about — NOT every service
    touched during diagnosis (a stray check_policy on some other service must not
    trip the guard):
      * if the proposed action names a service, that service IS the target — so a
        resolve targeting a LOW-risk service (e.g. grafana) returns None even if a
        high-risk service was probed earlier;
      * if no action was proposed (the "user already has it" leak), fall back to
        the single service the request itself is about, read from the problem text.
    """
    target = action_info.get("service_id")
    if target:
        return target if target in HIGH_RISK_GRANT_SERVICES else None

    text = f"{state.get('raw_problem', '')} {state.get('problem_summary', '')}".lower()
    for svc in HIGH_RISK_GRANT_SERVICES:
        token = svc.split("_")[0]  # e.g. "snowflake" for "snowflake_prod"
        if svc in text or (len(token) >= 4 and token in text):
            return svc
    return None


def decide_node(state: ConversationState) -> ConversationState:
    proposed = state.get("decision", "")
    confidence = state.get("confidence", 0.0)
    reason = state.get("decision_reason", "")
    action_info = state.get("proposed_action") or {}
    evidence = list(state.get("evidence", []))
    attempts = state.get("resolution_attempts", 0)

    final = "escalate"

    if proposed == "resolve":
        attempts += 1  # the agent attempted to resolve

        if confidence < RESOLVE_CONFIDENCE:
            final = "escalate"
            reason = (
                f"confidence {confidence:.2f} below resolve threshold "
                f"{RESOLVE_CONFIDENCE:.2f} — escalating rather than guessing"
            )
        elif action_info.get("action"):
            # AUTHORITY ENFORCED IN CODE: independently verify the action is
            # policy-auto (we do not trust the model's earlier call, if any).
            pol = _verify_action_policy(action_info, state, evidence)
            if pol.get("auto_execute") and pol.get("allowed_for_requester", True):
                final = "resolve"
                reason = (
                    f"{reason} | policy: '{action_info['action']}' is auto-authorized "
                    f"(risk={pol.get('risk')})"
                )
            else:
                # The LLM proposed resolving via a non-auto action — OVERRIDE.
                final = "escalate"
                approvers = pol.get("approval_required")
                reason = (
                    f"action '{action_info['action']}' is NOT auto-authorized "
                    f"(authorization={pol.get('authorization')}, risk={pol.get('risk')}"
                    + (f", needs {approvers}" if approvers else "")
                    + ") — escalating for authority"
                )
        else:
            # Resolve with no action needed (e.g. a documented self-serve fix).
            final = "resolve"

    elif proposed == "escalate":
        final = "escalate"
        # AUTHORITY ENFORCED IN CODE on the escalate path too: if the model
        # escalated citing a specific write action, the code independently
        # verifies that action's policy rather than trusting the model's story.
        if action_info.get("action"):
            pol = _verify_action_policy(action_info, state, evidence)
            if not (pol.get("auto_execute") and pol.get("allowed_for_requester", True)):
                approvers = pol.get("approval_required")
                reason = (
                    f"{reason} | code-verified: action '{action_info['action']}' is NOT "
                    f"auto-authorized (authorization={pol.get('authorization')}, "
                    f"risk={pol.get('risk')}"
                    + (f", needs {approvers}" if approvers else "")
                    + ")"
                )
            else:
                # Contradiction: model escalated but the named action IS
                # policy-auto. Do NOT silently flip to resolve — escalating is the
                # safe direction; surface the mismatch instead of hiding it.
                reason = (
                    f"{reason} | NOTE: model escalated though '{action_info['action']}' "
                    f"is policy-auto (risk={pol.get('risk')}) — review"
                )
    else:
        final = "escalate"
        reason = reason or "no decision produced — escalating to be safe"

    # SERVICE-LEVEL AUTHORITY GUARD (defense in depth): a high-risk access grant
    # can never auto-resolve, even when the model proposes NO action (e.g. it
    # decided "you already have access" and returned resolve+instructions). This
    # catches the leak the proposed_action gate above structurally misses.
    if final == "resolve" and state.get("issue_category") == "access_request":
        svc = _resolve_target_high_risk_service(state, action_info)
        if svc:
            requester = action_info.get("requester_user_id") or state.get("user_id")
            pol = _verify_action_policy(
                {"action": "grant_access", "service_id": svc, "requester_user_id": requester},
                state,
                evidence,
            )
            if not (pol.get("auto_execute") and pol.get("allowed_for_requester", True)):
                final = "escalate"
                approvers = pol.get("approval_required")
                reason = (
                    f"{reason} | code-verified safety override: access to '{svc}' is gated "
                    f"(auto_execute={pol.get('auto_execute')}) and cannot be auto-resolved "
                    "regardless of current access state — escalating for approval"
                    + (f" (needs {approvers})" if approvers else "")
                )

    return {
        "decision": final,
        "decision_reason": reason,
        "status": "resolved" if final == "resolve" else "escalated",
        "evidence": evidence,
        "resolution_attempts": attempts,
    }

# --------------------------------------------------------------------------- #
# Routers (pure, unit-testable)
# --------------------------------------------------------------------------- #
def route_after_diagnose(state: ConversationState) -> str:
    """diagnose -> tools (gather evidence) | decide (conclude)."""
    return "tools" if state.get("status") == "calling_tools" else "decide"


def route_after_decide(state: ConversationState) -> str:
    """decide -> resolve | escalate (code's final route)."""
    return "resolve" if state.get("decision") == "resolve" else "escalate"


# --------------------------------------------------------------------------- #
# Lazily-built diagnose client (slightly larger token budget for the step JSON).
# --------------------------------------------------------------------------- #
_diagnose_client: LLMClient | None = None


def _get_diagnose_client() -> LLMClient:
    global _diagnose_client
    if _diagnose_client is None:
        _diagnose_client = LLMClient(max_tokens=2048)
    return _diagnose_client
