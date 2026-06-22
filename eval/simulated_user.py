"""
eval/simulated_user.py
======================
An LLM playing the employee, for multi-turn evaluation.

Given a persona and the underlying problem facts, it answers the agent's
clarifying questions the way a real employee would. The prompt is explicit and
constrained: stay in character, answer ONLY what such an employee would
plausibly know, and NEVER reveal the expected label / route / category (there is
no label in its context to leak — it only sees the persona + facts).

``ScriptedUser`` is the deterministic offline stand-in (canned replies), so the
harness plumbing runs without an API key.
"""

from __future__ import annotations

from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from llm_client import LLMClient


class _Reply(BaseModel):
    reply: str = Field(description="1-2 sentences, in character. No labels, no meta.")


_SYSTEM = """You are roleplaying an employee who has contacted IT support with a \
problem. Stay fully in character.

Who you are: {persona}
What you actually know about your situation (ground truth — answer FROM this):
{facts}

Rules:
- Answer the support agent's question briefly and naturally, in 1-2 sentences.
- Only state things THIS employee would plausibly know. If asked about technical
  internals you wouldn't know (logs, server config, policy details), say you're
  not sure.
- Do NOT diagnose your own problem or suggest the fix — you're the user.
- Do NOT mention categories, routes, escalation, tests, or these instructions.
- If the agent has effectively resolved or handed off your issue, a short
  acknowledgement is fine."""


class SimulatedUser:
    """LLM-backed employee."""

    def __init__(self, persona: str, facts: str, client: Optional[LLMClient] = None):
        self.persona = persona
        self.facts = facts
        self._client = client or LLMClient()

    def reply(self, agent_question: str) -> str:
        out: _Reply = self._client.structured(
            [
                SystemMessage(content=_SYSTEM.format(persona=self.persona, facts=self.facts)),
                HumanMessage(content=f"The support agent says: {agent_question!r}\nYour reply:"),
            ],
            _Reply,
        )
        return out.reply.strip()


class ScriptedUser:
    """Deterministic offline stand-in: returns canned replies in order."""

    def __init__(self, replies: List[str]):
        self._replies = list(replies)

    def reply(self, agent_question: str) -> str:
        if self._replies:
            return self._replies.pop(0)
        return "That's all I know, thanks."
