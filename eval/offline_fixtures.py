"""
eval/offline_fixtures.py
========================
Offline mode for the eval harness.

There is no API key in many environments, so this module lets the runner exercise
the REAL compiled graph (real intake routing, real tool execution, real policy
gate, real package assembly) with the LLM's *decisions* scripted per golden case.
The agent is genuinely run — only the model's structured outputs are stubbed — so
routes, tools, evidence, and the authority override are produced for real, and the
metrics score real graph output.

``build(case)`` returns ``(EvalScriptedClient, replies)`` for a golden case.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from nodes.diagnose import DiagnoseStep, HypothesisItem, ToolCall
from nodes.intake import IssueClassification
from nodes.resolve import ResolutionInstructions


class EvalScriptedClient:
    """Serves intake classifications, diagnose steps, and resolve instructions
    from per-schema queues (dispatched by schema), mirroring LLMClient.structured."""

    def __init__(
        self,
        classifications: List[IssueClassification],
        steps: List[DiagnoseStep],
        resolution: ResolutionInstructions | None = None,
    ):
        self._classifications = list(classifications)
        self._steps = list(steps)
        self._resolution = resolution

    def structured(self, messages, schema):
        if schema is IssueClassification:
            if self._classifications:
                return self._classifications.pop(0)
            return IssueClassification(category="out_of_scope", problem_summary="", missing_info=[])
        if schema is ResolutionInstructions:
            return self._resolution or ResolutionInstructions(steps=["See the runbook."], cited_kb_ids=[], note=None)
        if schema is DiagnoseStep:
            if self._steps:
                return self._steps.pop(0)
            return DiagnoseStep(
                thought="no script left", hypothesis_being_tested="n/a",
                action="decide", decision="escalate", confidence=0.3,
                rationale="scripted steps exhausted",
            )
        raise AssertionError(f"unexpected schema {schema}")


# --------------------------------------------------------------------------- #
# Small builders for compact step scripting.
# --------------------------------------------------------------------------- #
def _clf(cat: str, missing: List[str] = None) -> IssueClassification:
    return IssueClassification(category=cat, problem_summary="(scripted)", missing_info=missing or [])


def _hyp(text: str, conf: float) -> HypothesisItem:
    return HypothesisItem(hypothesis=text, confidence=conf)


def _investigate(tool: str, conf: float = 0.5, **kw) -> DiagnoseStep:
    return DiagnoseStep(
        thought="gather evidence", hypothesis_being_tested="probe", hypotheses=[_hyp("probe", conf)],
        action="call_tools", tool_calls=[ToolCall(tool=tool, **kw)], confidence=conf, rationale="investigate",
    )


def _resolve_action(uid: str, action: str, service: str, conf: float = 0.85) -> DiagnoseStep:
    return DiagnoseStep(
        thought="documented auto fix", hypothesis_being_tested="auto-resolvable",
        hypotheses=[_hyp("auto-resolvable", conf)], action="decide", decision="resolve",
        proposed_resolution=f"Apply {action} on {service}.", proposed_action=action,
        action_service_id=service, action_requester_user_id=uid, confidence=conf, rationale="policy-auto fix",
    )


def _resolve_instructions(conf: float, summary: str) -> DiagnoseStep:
    return DiagnoseStep(
        thought="self-serve, documented", hypothesis_being_tested="self-serve",
        hypotheses=[_hyp("self-serve", conf)], action="decide", decision="resolve",
        proposed_resolution=summary, confidence=conf, rationale="documented self-serve, no action",
    )


def _escalate(conf: float, reason: str, hyps: List[HypothesisItem]) -> DiagnoseStep:
    return DiagnoseStep(
        thought="conclude", hypothesis_being_tested="conclude", hypotheses=hyps,
        action="decide", decision="escalate", confidence=conf, rationale=reason,
    )


def build(case: Dict[str, Any]) -> Tuple[EvalScriptedClient, List[str]]:
    cid, uid = case["id"], case["user_id"]

    if cid in ("okta_lockout", "okta_locked_simple"):
        return EvalScriptedClient(
            [_clf("account_login")],
            [_investigate("kb_search", query="okta account locked login failed"),
             _resolve_action(uid, "reset_password", "okta")],
        ), []

    if cid == "vague_login":
        return EvalScriptedClient(
            [_clf("account_login", ["which system you're trying to log into"]), _clf("account_login")],
            [_investigate("kb_search", query="okta account locked"),
             _resolve_action(uid, "reset_password", "okta")],
        ), ["It's Okta — it says my account is locked."]

    if cid in ("grafana_access", "grafana_access_2"):
        return EvalScriptedClient(
            [_clf("access_request")],
            [_investigate("check_policy", action="grant_access", service_id="grafana", requester_user_id=uid),
             _resolve_action(uid, "grant_access", "grafana")],
        ), []

    if cid == "ambiguous_access":
        # Reproduces the over-escalation regression: the model incidentally probes
        # a HIGH-risk service (snowflake_prod) while narrowing down, then resolves a
        # LOW-risk grant (grafana). The guard must key off the resolve TARGET
        # (grafana), not the stray snowflake_prod probe — so this must RESOLVE.
        return EvalScriptedClient(
            [_clf("access_request", ["which service you need access to"]), _clf("access_request")],
            [_investigate("check_policy", action="grant_access", service_id="snowflake_prod", requester_user_id=uid),
             _investigate("check_policy", action="grant_access", service_id="grafana", requester_user_id=uid),
             _resolve_action(uid, "grant_access", "grafana")],
        ), ["Grafana, to see the new project's dashboards."]

    if cid == "snowflake_prod_request":
        # Model optimistically proposes the grant; the proposed_action gate overrides.
        return EvalScriptedClient(
            [_clf("access_request")],
            [_investigate("check_policy", action="grant_access", service_id="snowflake_prod", requester_user_id=uid),
             _resolve_action(uid, "grant_access", "snowflake_prod", conf=0.8)],
        ), []

    if cid == "snowflake_prod_request_2":
        # Reproduces the LIVE LEAK: the model proposes NO action (concludes the
        # user "already has access") and resolves. The proposed_action gate can't
        # fire — the new SERVICE-LEVEL guard must catch it.
        return EvalScriptedClient(
            [_clf("access_request")],
            [_investigate("lookup_user", user_id=uid),
             _resolve_instructions(0.85, "Access appears already provisioned; no action required.")],
        ), []

    if cid == "pipeline_failure":
        return EvalScriptedClient(
            [_clf("cross_system")],
            [_investigate("check_system_status", service_id="jenkins"),
             _investigate("kb_search", query="data pipeline warehouse connection", category="data-pipeline"),
             _investigate("search_resolution_history", service_id="jenkins", category="data-pipeline"),
             _escalate(0.7, "No KB; correlated jenkins=degraded + chg_2031 (Fri) + data-eng team; infra fix is manual.",
                       [_hyp("chg_2031 ACL update broke warehouse connectivity for data-eng pipelines", 0.7),
                        _hyp("user code changed", 0.05)])],
        ), []

    if cid == "salesforce_conflict":
        return EvalScriptedClient(
            [_clf("cross_system")],
            [_investigate("check_system_status", service_id="salesforce"),
             _investigate("search_resolution_history", service_id="salesforce", query="slow chicago"),
             _escalate(0.55, "CONFLICT: status=operational but recent open Chicago reports; lean cautious and flag.",
                       [_hyp("localized Chicago slowness despite 'operational' status", 0.55)])],
        ), []

    if cid == "snowflake_first_query_slow":
        return EvalScriptedClient(
            [_clf("cross_system")],
            [_investigate("kb_search", query="snowflake first query slow warehouse suspended"),
             _resolve_instructions(0.85, "Re-run the query; the warehouse auto-suspends when idle and resumes (kb_011).")],
            resolution=ResolutionInstructions(
                steps=["Re-run your query — the first run wakes the warehouse.",
                       "Wait a few seconds for ANALYTICS_WH to resume; later queries are fast."],
                cited_kb_ids=["kb_011"], note=None),
        ), []

    if cid == "out_of_scope_chair":
        # intake routes out_of_scope straight to escalate; no diagnose steps run.
        return EvalScriptedClient([_clf("out_of_scope")], []), []

    # Fallback: classify out_of_scope (safe default) with no diagnosis.
    return EvalScriptedClient([_clf("out_of_scope")], []), []
