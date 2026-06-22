"""Evaluation harness for the IT support agent.

Wraps the compiled LangGraph app (no agent changes) and scores its behavior
against a labeled golden set: classification accuracy, escalation precision/recall
(with must_escalate recall called out separately), tool-trajectory coverage,
LLM-as-judge resolution correctness + groundedness, turns-to-resolution, and a
deflection-rate business proxy.
"""
