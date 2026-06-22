"""
nodes/intake.py
===============
The REAL intake node — the agent's first touch point.

Responsibilities (and nothing more — intake does not diagnose or act):
  1. Resolve the session's ``user_id`` into a full ``user_context`` via the
     ``lookup_user`` read tool.
  2. Classify the problem into EXACTLY ONE of four categories with a constrained,
     schema-validated LLM call.
  3. If the problem is too vague to classify confidently, ask ONE clarifying
     question and stop — never guess.

The classification prompt is deliberately explicit and constrained: vague prompts
are exactly where an agent drifts, so the four categories, the precise definition
of out-of-scope, and the strict output schema together form the contract.
"""

from __future__ import annotations

from typing import List, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from llm_client import LLMClient, get_client
from state import ConversationState
from tools.read_tools import lookup_user

# The four — and only four — categories. Kept as a module constant so the schema,
# the prompt, and the router can never drift apart.
Category = Literal["account_login", "access_request", "cross_system", "out_of_scope"]


class IssueClassification(BaseModel):
    """Strict response shape for the classifier — and nothing else."""

    category: Category = Field(
        description="The single best-fit category for the user's problem.",
    )
    problem_summary: str = Field(
        description="One neutral sentence restating the user's problem in IT terms.",
    )
    missing_info: List[str] = Field(
        default_factory=list,
        description=(
            "Specific facts needed to classify or act confidently. Leave EMPTY if "
            "the problem is already clear. If non-empty, the system will ask the "
            "user instead of acting on `category`."
        ),
    )


_CLASSIFIER_SYSTEM = """You are the intake stage of an IT support agent. Your only \
job is to classify an employee's IT problem into EXACTLY ONE category and restate \
it. You do NOT solve the problem or suggest fixes.

Classify into exactly one of these four categories:

- "account_login": Sign-in, password, lockout, or MFA problems for an identity/SSO \
account (e.g. Okta, or logging into an app through SSO). The user cannot get INTO \
an account they already have.
- "access_request": The user wants NEW access or permissions to a service they do \
not yet have (e.g. "I need access to Grafana / Snowflake / a dashboard").
- "cross_system": A problem spanning multiple systems or infrastructure — pipeline/ \
job failures, things "broken since" a date, or symptoms that require correlating \
several services (e.g. "our data pipeline keeps failing", "builds error out \
connecting to the warehouse").
- "out_of_scope": Anything that is NOT a software-access or IT-system issue — \
physical hardware repair (broken chair, monitor, laptop hardware), procurement/ \
purchasing, facilities, or HR/people matters. These cannot be resolved by this \
agent.

Rules:
- Choose the single best-fit category. Do not invent categories.
- If key information is missing and you genuinely cannot tell which category \
applies, still give your best-guess category, but list the missing facts in \
`missing_info`. When `missing_info` is non-empty the system will ask the user a \
clarifying question rather than act on your guess. Do NOT guess silently.
- If the problem is clearly an IT/software issue and the category is obvious, leave \
`missing_info` empty.
- `problem_summary` must be one neutral sentence, no solutions.
"""


def _clarifying_question(missing_info: List[str]) -> str:
    """Turn the missing facts into a single, natural clarifying question."""
    needs = "; ".join(m.strip().rstrip("?.") for m in missing_info if m.strip())
    return (
        f"To point you to the right help, could you tell me a bit more — {needs}?"
        if needs
        else "Could you share a few more details about the problem you're seeing?"
    )


def intake_node(
    state: ConversationState,
    client: LLMClient | None = None,
) -> ConversationState:
    """Resolve the user, classify the problem, and decide whether to ask back.

    Returns a partial state update (LangGraph merges it into the running state).
    """
    client = client or get_client()
    user_id = state["user_id"]
    raw_problem = state["raw_problem"]

    # 1) Identity → context. Called directly in code (not via the LLM): the
    #    session already knows who is asking, so there's nothing to "decide".
    user_context = lookup_user.invoke({"user_id": user_id})

    # 2) Constrained classification.
    result: IssueClassification = client.structured(
        [
            SystemMessage(content=_CLASSIFIER_SYSTEM),
            HumanMessage(content=f"Employee problem: {raw_problem!r}"),
        ],
        IssueClassification,
    )

    update: ConversationState = {
        "user_context": user_context,
        "issue_category": result.category,
        "problem_summary": result.problem_summary,
    }

    # 3) Vague → ask exactly one question and stop. Do not route onward.
    if result.missing_info:
        question = _clarifying_question(result.missing_info)
        update["clarifications"] = state.get("clarifications", []) + [question]
        update["status"] = "needs_clarification"
        return update

    # Confident classification: hand off to routing (diagnose vs escalate).
    update["status"] = (
        "out_of_scope" if result.category == "out_of_scope" else "diagnosing"
    )
    return update
