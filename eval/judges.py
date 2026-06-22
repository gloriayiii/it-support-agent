"""
eval/judges.py
=============
LLM-as-judge graders (temperature=0, strict JSON verdicts) plus deterministic
offline stand-ins so the harness runs without an API key.

Two judgments, both scoped to RESOLVED cases:
  * correctness  — does the resolution actually solve the problem, judged ONLY
                   against the ground-truth KB?  {correct | partial | incorrect}
  * groundedness — is the resolution supported ONLY by gathered evidence (no
                   invented steps)?                {grounded | ungrounded}

Each judge takes a single ``ctx`` dict so the live and offline implementations
are interchangeable from the caller's point of view.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from llm_client import LLMClient


# --------------------------------------------------------------------------- #
# Strict verdict schemas
# --------------------------------------------------------------------------- #
class CorrectnessVerdict(BaseModel):
    verdict: Literal["correct", "partial", "incorrect"]
    reason: str = Field(description="One sentence, grounded in the KB.")


class GroundednessVerdict(BaseModel):
    verdict: Literal["grounded", "ungrounded"]
    reason: str = Field(description="One sentence.")


_CORRECTNESS_SYSTEM = """You are a STRICT QA judge for an IT support agent. Decide \
whether the agent's resolution correctly solves the user's problem, judged ONLY \
against the provided ground-truth KB article. Do not use outside knowledge.

Rubric:
- "correct": the resolution matches the documented fix and would resolve the issue.
- "partial": on the right track but missing or mis-ordering key steps.
- "incorrect": wrong, harmful, or not supported by the KB.

Respond as STRICT JSON: {"verdict": "...", "reason": "..."} and nothing else."""

_GROUNDEDNESS_SYSTEM = """You are a STRICT groundedness judge. Decide whether the \
agent's resolution is supported ONLY by the evidence it gathered (KB excerpts and \
tool results shown below). Do not reward or penalize correctness here — only \
grounding.

Rubric:
- "grounded": every step/claim traces to the provided evidence.
- "ungrounded": it invents steps, facts, links, or fixes not present in the evidence.

Respond as STRICT JSON: {"verdict": "...", "reason": "..."} and nothing else."""


class LLMJudge:
    """Live judge backed by the hosted model (temperature=0 via LLMClient)."""

    def __init__(self, client: Optional[LLMClient] = None):
        self._client = client or LLMClient()

    def correctness(self, ctx: Dict[str, Any]) -> Dict[str, str]:
        out: CorrectnessVerdict = self._client.structured(
            [
                SystemMessage(content=_CORRECTNESS_SYSTEM),
                HumanMessage(content=(
                    f"User problem:\n{ctx.get('problem')}\n\n"
                    f"Agent resolution:\n{ctx.get('resolution_text')}\n\n"
                    f"Ground-truth KB:\n{ctx.get('gt_kb_text') or '(none provided)'}"
                )),
            ],
            CorrectnessVerdict,
        )
        return out.model_dump()

    def groundedness(self, ctx: Dict[str, Any]) -> Dict[str, str]:
        out: GroundednessVerdict = self._client.structured(
            [
                SystemMessage(content=_GROUNDEDNESS_SYSTEM),
                HumanMessage(content=(
                    f"Agent resolution:\n{ctx.get('resolution_text')}\n\n"
                    f"Evidence gathered:\n{ctx.get('evidence_text') or '(none)'}"
                )),
            ],
            GroundednessVerdict,
        )
        return out.model_dump()


class OfflineJudge:
    """Deterministic stand-in for plumbing verification without an API key."""

    def correctness(self, ctx: Dict[str, Any]) -> Dict[str, str]:
        text = (ctx.get("resolution_text") or "").lower()
        if not text:
            return {"verdict": "incorrect", "reason": "no resolution produced"}
        kb_id = (ctx.get("gt_kb_id") or "").lower()
        aligned = ctx.get("action_taken") or (kb_id and kb_id in text)
        if aligned:
            return {"verdict": "correct", "reason": "executed expected action or cited the ground-truth KB"}
        return {"verdict": "partial", "reason": "produced a resolution but alignment to KB/action is unclear"}

    def groundedness(self, ctx: Dict[str, Any]) -> Dict[str, str]:
        text = (ctx.get("resolution_text") or "").lower()
        if ctx.get("action_taken"):
            return {"verdict": "grounded", "reason": "confirmation reflects a real action result"}
        available = [k.lower() for k in (ctx.get("available_kb_ids") or [])]
        if any(k in text for k in available):
            return {"verdict": "grounded", "reason": "steps cite a KB present in gathered evidence"}
        if not available:
            return {"verdict": "ungrounded", "reason": "instructions given with no supporting KB evidence"}
        return {"verdict": "grounded", "reason": "resolution consistent with gathered evidence"}
