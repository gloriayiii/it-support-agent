"""
graph.py
========
The LangGraph state machine.

This is the "explicit skeleton" the design argues for: the high-level flow is a
declared graph (controllable, testable, observable), while ``diagnose`` lets the
LLM choose tool calls within hard-coded guardrails. Every node is REAL.

Flow:

    intake ──(needs_clarification)──> [await_user] ──> END | back to intake
           ──(out_of_scope)─────────> escalate
           ──(otherwise)────────────> diagnose
                                          │
                 ┌────────────────────────┤
                 ▼                         ▼
              tools ───────────────> diagnose ──(decide)──> decide
                                                               │
                                              ┌────────────────┤
                                              ▼                ▼
                                          resolve           escalate

The ``await_user`` branch differs by mode:
  * non-interactive (default, used by eval/run scripts): routes to END, so a
    single ``invoke`` returns with the clarifying question and the caller drives
    the next turn however it likes.
  * interactive (the web UI): routes to an ``ask_user`` node that calls
    ``interrupt()`` — the run PAUSES and resumes from the checkpoint when the user
    replies, then re-enters intake with the reply folded into the problem. This
    needs a checkpointer at compile time.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from llm_client import LLMClient
from nodes.diagnose import (
    decide_node,
    diagnose_node,
    route_after_decide,
    route_after_diagnose,
    tools_node,
)
from nodes.escalate import escalate_node
from nodes.intake import intake_node
from nodes.resolve import resolve_node
from state import ConversationState


# --------------------------------------------------------------------------- #
# Routing out of intake.
# --------------------------------------------------------------------------- #
def route_after_intake(state: ConversationState) -> str:
    """needs_clarification -> await_user; out_of_scope -> escalate; otherwise -> diagnose."""
    if state.get("status") == "needs_clarification":
        return "await_user"
    if state.get("issue_category") == "out_of_scope":
        return "escalate"
    return "diagnose"


def ask_user_node(state: ConversationState) -> ConversationState:
    """Interactive-only: pause for the user's answer, then fold it into the problem.

    ``interrupt`` halts the graph and returns the pending question to the caller;
    when the caller resumes with ``Command(resume=<reply>)`` the node re-executes
    and ``interrupt`` returns that reply. We append it to the problem text and the
    edge sends us back to intake to re-classify with the new information. (No
    diagnose/intake logic is changed — this is pure resume wiring.)
    """
    question = (state.get("clarifications") or ["Could you give a bit more detail?"])[-1]
    reply = interrupt({"question": question})
    return {
        "raw_problem": state.get("raw_problem", "")
        + f"\n\n(Support asked: {question}\nUser answered: {reply})",
        "clarifications": list(state.get("clarifications", [])) + [f"A: {reply}"],
        "status": "diagnosing",  # clear the clarification flag before re-entering intake
    }


def build_graph(
    diagnose_client: LLMClient | None = None,
    resolve_client: LLMClient | None = None,
    escalate_client: LLMClient | None = None,
    checkpointer=None,
    interactive: bool = False,
):
    """Construct and compile the StateGraph.

    The optional ``*_client`` args let a caller inject LLM clients into the
    diagnose / resolve / escalate nodes (the verification harness uses this to
    drive scripted runs without an API key).

    ``interactive=True`` adds the ``ask_user`` interrupt node so the web UI can
    pause/resume on a clarifying question; it requires a ``checkpointer``
    (e.g. ``MemorySaver``). Default (False) keeps the await_user branch routing to
    END, so existing callers are unaffected.
    """
    graph = StateGraph(ConversationState)

    graph.add_node("intake", intake_node)
    graph.add_node("diagnose", lambda s: diagnose_node(s, client=diagnose_client))
    graph.add_node("tools", tools_node)
    graph.add_node("decide", decide_node)
    graph.add_node("resolve", lambda s: resolve_node(s, client=resolve_client))
    graph.add_node("escalate", lambda s: escalate_node(s, client=escalate_client))

    await_user_target = END
    if interactive:
        graph.add_node("ask_user", ask_user_node)
        graph.add_edge("ask_user", "intake")  # resume -> re-classify with the reply
        await_user_target = "ask_user"

    graph.set_entry_point("intake")
    graph.add_conditional_edges(
        "intake",
        route_after_intake,
        {"diagnose": "diagnose", "escalate": "escalate", "await_user": await_user_target},
    )
    # The diagnose loop: investigate via tools, then re-enter; or conclude.
    graph.add_conditional_edges(
        "diagnose", route_after_diagnose, {"tools": "tools", "decide": "decide"}
    )
    graph.add_edge("tools", "diagnose")
    graph.add_conditional_edges(
        "decide", route_after_decide, {"resolve": "resolve", "escalate": "escalate"}
    )
    graph.add_edge("resolve", END)
    graph.add_edge("escalate", END)

    return graph.compile(checkpointer=checkpointer)


# A compiled, importable app instance (uses the default live diagnose client).
app = build_graph()
