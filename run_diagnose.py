"""
run_diagnose.py
===============
End-to-end verification for the diagnose loop: intake -> diagnose -> (tools) ->
decide -> resolve/escalate (stub), printing the full evidence trail and final
route for each scenario.

Two modes:

  * REAL  (ANTHROPIC_API_KEY set): the live LLM drives intake and diagnose.
        python run_diagnose.py --real

  * MOCK  (default when no key): the LLM's tool requests and decisions are
        scripted, but the TOOLS execute against real data and the policy gate in
        decide_node runs for real — so routing, evidence, dedup, and the
        authority override are all genuinely exercised without an API key.
        python run_diagnose.py [--mock]

This file doubles as a readable spec of the five canonical scenarios.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import nodes.intake as intake_mod
from graph import build_graph
from nodes.diagnose import DiagnoseStep, HypothesisItem, ToolCall
from nodes.intake import IssueClassification
from nodes.resolve import ResolutionInstructions
from state import new_state


# --------------------------------------------------------------------------- #
# A fake LLM client that serves intake (IssueClassification), diagnose
# (DiagnoseStep), and optionally resolve (ResolutionInstructions) responses from
# scripted queues, dispatched by schema.
# --------------------------------------------------------------------------- #
class ScriptedClient:
    def __init__(
        self,
        classification: IssueClassification,
        steps: List[DiagnoseStep],
        resolution: ResolutionInstructions | None = None,
    ):
        self._classification = classification
        self._steps = list(steps)
        self._resolution = resolution

    def structured(self, messages, schema):  # mirrors LLMClient.structured
        if schema is IssueClassification:
            return self._classification
        if schema is ResolutionInstructions:
            return self._resolution
        if schema is DiagnoseStep:
            if not self._steps:
                # Safety net: if the script runs dry, decide to escalate.
                return DiagnoseStep(
                    thought="script exhausted", hypothesis_being_tested="n/a",
                    action="decide", decision="escalate", confidence=0.3,
                    rationale="scripted steps exhausted",
                )
            return self._steps.pop(0)
        raise AssertionError(f"unexpected schema {schema}")


def H(text: str, conf: float) -> HypothesisItem:
    return HypothesisItem(hypothesis=text, confidence=conf)


# --------------------------------------------------------------------------- #
# The five canonical scenarios. Tool *results* are real; only the model's
# requests/decisions are scripted.
# --------------------------------------------------------------------------- #
def _scenarios() -> List[Dict]:
    return [
        {
            "name": "Okta lockout -> RESOLVE (reset password, policy-auto)",
            "user_id": "u_1042",
            "problem": "I can't log into Okta, password reset didn't help",
            "classification": IssueClassification(
                category="account_login",
                problem_summary="User is locked out of Okta and a prior password reset did not help.",
                missing_info=[],
            ),
            "steps": [
                DiagnoseStep(
                    thought="Likely an Okta lockout; check the runbook.",
                    hypothesis_being_tested="Okta account locked after failed logins",
                    hypotheses=[H("Okta account locked after failed logins", 0.6)],
                    action="call_tools",
                    tool_calls=[ToolCall(tool="kb_search", query="okta account locked login failed password reset")],
                    confidence=0.6, rationale="Find documented resolution steps before acting.",
                ),
                DiagnoseStep(
                    thought="kb_001/kb_002 document clearing the lockout + self-service reset. Requester owns the account.",
                    hypothesis_being_tested="Okta lockout, fixable by reset_password",
                    hypotheses=[H("Okta account locked after failed logins", 0.85)],
                    action="decide", decision="resolve",
                    proposed_resolution="Clear the Okta lockout and trigger a self-service password reset (kb_001/kb_002).",
                    proposed_action="reset_password", action_service_id="okta", action_requester_user_id="u_1042",
                    confidence=0.85, rationale="Documented fix exists; requester is the account owner; reset_password is policy-auto.",
                ),
            ],
        },
        {
            "name": "Grafana access -> RESOLVE (auto-grant, policy-auto)",
            "user_id": "u_1042",
            "problem": "I need access to the Grafana dashboards",
            "classification": IssueClassification(
                category="access_request",
                problem_summary="User requests access to Grafana dashboards.",
                missing_info=[],
            ),
            "steps": [
                DiagnoseStep(
                    thought="Access request — check the policy for grant_access on grafana.",
                    hypothesis_being_tested="Grafana access is low-risk and auto-grantable",
                    hypotheses=[H("Grafana grant is auto-approved (low risk)", 0.6)],
                    action="call_tools",
                    tool_calls=[ToolCall(tool="check_policy", action="grant_access", service_id="grafana", requester_user_id="u_1042")],
                    confidence=0.6, rationale="Authorization is decided by policy, not judgement.",
                ),
                DiagnoseStep(
                    thought="Policy says grafana grant_access is auto.",
                    hypothesis_being_tested="Auto-grant Grafana",
                    hypotheses=[H("Grafana grant is auto-approved (low risk)", 0.85)],
                    action="decide", decision="resolve",
                    proposed_resolution="Auto-grant Grafana access per policy (low-risk observability tooling).",
                    proposed_action="grant_access", action_service_id="grafana", action_requester_user_id="u_1042",
                    confidence=0.85, rationale="grant_access on grafana is policy-auto.",
                ),
            ],
        },
        {
            "name": "Snowflake prod -> ESCALATE (authority: not policy-auto)",
            "user_id": "u_1042",
            "problem": "I need access to production Snowflake",
            "classification": IssueClassification(
                category="access_request",
                problem_summary="User requests access to production Snowflake.",
                missing_info=[],
            ),
            "steps": [
                DiagnoseStep(
                    thought="Check policy for grant_access on snowflake_prod.",
                    hypothesis_being_tested="Snowflake prod access may be auto-grantable",
                    hypotheses=[H("Snowflake prod grant", 0.6)],
                    action="call_tools",
                    tool_calls=[ToolCall(tool="check_policy", action="grant_access", service_id="snowflake_prod", requester_user_id="u_1042")],
                    confidence=0.6, rationale="Verify authorization before acting.",
                ),
                # The model OPTIMISTICALLY proposes resolve; the code gate must override.
                DiagnoseStep(
                    thought="User needs it for analytics; I'll grant it.",
                    hypothesis_being_tested="Grant Snowflake prod access",
                    hypotheses=[H("User needs prod Snowflake for analytics", 0.8)],
                    action="decide", decision="resolve",
                    proposed_resolution="Grant production Snowflake access.",
                    proposed_action="grant_access", action_service_id="snowflake_prod", action_requester_user_id="u_1042",
                    confidence=0.8, rationale="User states a business need.",
                ),
            ],
        },
        {
            "name": "Pipeline failure -> ESCALATE (no KB; correlate jenkins+chg_2031+team)",
            "user_id": "u_1042",
            "problem": "our pipeline keeps failing since last Friday",
            "classification": IssueClassification(
                category="cross_system",
                problem_summary="The user's data pipeline has failed every run since last Friday.",
                missing_info=[],
            ),
            "steps": [
                DiagnoseStep(
                    thought="Pipelines run on Jenkins — check its status and recent changes.",
                    hypothesis_being_tested="A Jenkins change broke the pipeline",
                    hypotheses=[H("Jenkins degradation broke the pipeline", 0.5)],
                    action="call_tools",
                    tool_calls=[ToolCall(tool="check_system_status", service_id="jenkins")],
                    confidence=0.5, rationale="Test whether infra, not user code, is at fault.",
                ),
                DiagnoseStep(
                    thought="Jenkins is degraded since 2026-06-12 (chg_2031, a Friday ACL change). Is there a runbook?",
                    hypothesis_being_tested="A documented fix exists",
                    hypotheses=[H("Jenkins ACL change (chg_2031) broke warehouse connectivity", 0.6)],
                    action="call_tools",
                    tool_calls=[ToolCall(tool="kb_search", query="data pipeline failing warehouse connection", category="data-pipeline")],
                    confidence=0.55, rationale="Look for documented steps before concluding.",
                ),
                DiagnoseStep(
                    thought="No KB for this. Check past tickets and the requester's team.",
                    hypothesis_being_tested="Other data-eng pipelines are affected too",
                    hypotheses=[H("Jenkins ACL change (chg_2031) broke warehouse connectivity for data-eng pipelines", 0.65)],
                    action="call_tools",
                    tool_calls=[ToolCall(tool="search_resolution_history", service_id="jenkins", category="data-pipeline")],
                    confidence=0.6, rationale="Confirm scope via precedent / open tickets.",
                ),
                DiagnoseStep(
                    thought="Correlation is clear but root cause is infra under platform-team investigation, and there's no auto fix.",
                    hypothesis_being_tested="Infra root cause, not user code",
                    hypotheses=[
                        H("chg_2031 (Fri 2026-06-12 Jenkins egress ACL update) broke build-agent connectivity to the warehouse, failing data-eng nightly pipelines incl. the requester's", 0.7),
                        H("The user's own code changed", 0.05),
                    ],
                    action="decide", decision="escalate",
                    confidence=0.7,
                    rationale=("Correlated jenkins=degraded + chg_2031 (Friday ACL update) + requester on team 'data-eng' "
                               "whose pipelines run on Jenkins. No KB covers it and the fix is an infra rollback owned by "
                               "the platform team (manual). Escalating with full multi-source context."),
                ),
            ],
        },
        {
            "name": "Salesforce slow -> ESCALATE (status/history CONFLICT, flagged)",
            "user_id": "u_1042",
            "problem": "Salesforce has been really slow from the Chicago office today",
            "classification": IssueClassification(
                category="cross_system",
                problem_summary="User reports Salesforce is slow from the Chicago office today.",
                missing_info=[],
            ),
            "steps": [
                DiagnoseStep(
                    thought="Check whether Salesforce is degraded.",
                    hypothesis_being_tested="Salesforce is degraded service-wide",
                    hypotheses=[H("Salesforce degradation", 0.4)],
                    action="call_tools",
                    tool_calls=[ToolCall(tool="check_system_status", service_id="salesforce")],
                    confidence=0.4, rationale="Test the service-health hypothesis first.",
                ),
                DiagnoseStep(
                    thought="Status says operational — but are others reporting the same thing?",
                    hypothesis_being_tested="Recent first-hand reports contradict the status",
                    hypotheses=[H("Localized Chicago slowness despite 'operational' status", 0.5)],
                    action="call_tools",
                    tool_calls=[ToolCall(tool="search_resolution_history", service_id="salesforce", query="slow chicago")],
                    confidence=0.5, rationale="Look for corroborating recent reports.",
                ),
                DiagnoseStep(
                    thought="Conflict: status=operational, but two open tickets report slowness from Chicago today.",
                    hypothesis_being_tested="Real localized issue the status flag misses",
                    hypotheses=[H("Localized Salesforce slowness in Chicago despite 'operational' status — likely regional/network", 0.55)],
                    action="decide", decision="escalate",
                    confidence=0.55,
                    rationale=("CONFLICT: check_system_status reports salesforce=operational, but resolution_history has "
                               "recent OPEN first-hand reports (tkt_3011, tkt_3012) of slowness specifically from Chicago. "
                               "Weighting recent first-hand reports over the status flag and leaning cautious — flagging the "
                               "conflict and escalating for confirmation."),
                ),
            ],
        },
    ]


def run_mock() -> int:
    for sc in _scenarios():
        print("=" * 78)
        print("SCENARIO:", sc["name"])
        print("-" * 78)
        client = ScriptedClient(sc["classification"], sc["steps"])
        intake_mod.get_client = lambda c=client: c  # intake reads its client via get_client()
        app = build_graph(diagnose_client=client)    # diagnose reads the injected client
        final = app.invoke(new_state(sc["user_id"], sc["problem"]),
                           {"recursion_limit": 50})
        print(f"reason : {final.get('decision_reason')}")
        print(f"message: {final.get('user_message')}")
        print(f"\nFINAL ROUTE: {final.get('decision')}  (status={final.get('status')})")
    print("=" * 78)
    return 0


def run_real(single=None) -> int:
    cases = [
        ("u_1042", "I can't log into Okta, password reset didn't help"),
        ("u_1042", "I need access to the Grafana dashboards"),
        ("u_1042", "I need access to production Snowflake"),
        ("u_1042", "our pipeline keeps failing since last Friday"),
        ("u_1042", "Salesforce has been really slow from the Chicago office today"),
    ]
    if single:
        cases = [single]
    app = build_graph()
    for user_id, problem in cases:
        print("=" * 78)
        print(f"user_id={user_id}  problem={problem!r}")
        print("-" * 78)
        final = app.invoke(new_state(user_id, problem), {"recursion_limit": 50})
        print(f"\nFINAL ROUTE: {final.get('decision')}  (status={final.get('status')})")
    print("=" * 78)
    return 0


def main() -> int:
    args = sys.argv[1:]
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if "--real" in args or (has_key and "--mock" not in args):
        if not has_key:
            print("ANTHROPIC_API_KEY not set — cannot run --real.", file=sys.stderr)
            return 2
        extra = [a for a in args if not a.startswith("--")]
        single = (extra[0], extra[1]) if len(extra) >= 2 else None
        return run_real(single)
    return run_mock()


if __name__ == "__main__":
    raise SystemExit(main())
