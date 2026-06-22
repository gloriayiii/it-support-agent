"""
llm_client.py
=============
A thin wrapper around the hosted LLM, exposing exactly two capabilities the
agent needs:

  1. ``chat_with_tools`` — a chat turn where the model may call LangChain tools.
  2. ``structured``      — a chat turn constrained to a typed (Pydantic) schema.

Everything provider-specific lives here, so swapping the model is a one-line
change (``MODEL`` below) and nothing else in the codebase needs to know which
vendor or model is in use.

Backend: Anthropic Claude, accessed through ``langchain-anthropic`` (which calls
the official ``anthropic`` SDK underneath). We use the LangChain wrapper rather
than the raw SDK because the rest of the system is built on LangChain tools and
LangGraph — ``bind_tools`` and ``with_structured_output`` let the LLM speak the
same tool objects the graph already defines, with no hand-written JSON-schema
glue.

Determinism note: the eval harness wants reproducible runs, so we set
``temperature=0`` (exposed as the ``TEMPERATURE`` knob) and constrain output with
a strict Pydantic schema. ``temperature`` lives in this one place; if a future
model rejects sampling parameters, handle it here rather than scattering
model-specific logic across the codebase.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Type, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

# --------------------------------------------------------------------------- #
# The single place to swap the model / provider.
# --------------------------------------------------------------------------- #
MODEL = "claude-sonnet-4-6"
TEMPERATURE = 0          # deterministic intent
MAX_TOKENS = 1024        # intake/diagnose turns are short

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """Thin façade over the chat model. One instance is reused across nodes."""

    def __init__(
        self,
        model: str = MODEL,
        max_tokens: int = MAX_TOKENS,
        max_retries: int = 2,
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self._llm: BaseChatModel = ChatAnthropic(
                    model=model,
                    max_tokens=max_tokens,
                    max_retries=max_retries,
                    timeout=timeout,
                    temperature=TEMPERATURE,
                )

    # ----- (a) chat with tool-calling ------------------------------------- #
    def chat_with_tools(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[BaseTool],
        tool_choice: Any | None = None,
    ) -> BaseMessage:
        """One chat turn in which the model may request tool calls.

        Returns the raw assistant ``BaseMessage``; inspect ``.tool_calls`` to see
        what the model wants to run. The caller owns the agentic loop (executing
        tools and feeding results back) — this wrapper stays stateless.
        """
        bind_kwargs: dict[str, Any] = {}
        if tool_choice is not None:
            bind_kwargs["tool_choice"] = tool_choice
        return self._llm.bind_tools(list(tools), **bind_kwargs).invoke(messages)

    # ----- (b) structured JSON output ------------------------------------- #
    def structured(
        self,
        messages: Sequence[BaseMessage],
        schema: Type[T],
    ) -> T:
        """One chat turn constrained to ``schema`` (a Pydantic model).

        The response is parsed and validated into an instance of ``schema``;
        invalid or extra fields cannot leak through. Used by intake to force the
        classifier into a fixed JSON shape.
        """
        return self._llm.with_structured_output(schema).invoke(messages)


# A module-level default instance for convenience; nodes may also build their own.
_default_client: LLMClient | None = None


def get_client() -> LLMClient:
    """Return a lazily-created shared client (avoids constructing one at import)."""
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client
