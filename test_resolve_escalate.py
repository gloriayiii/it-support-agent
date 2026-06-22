"""
test_resolve_escalate.py
========================
Unit tests for the closing flow: the WRITE action tools (defense-in-depth policy
refusal), code-assembled handoff package, and the resolve/escalate nodes.

Plain asserts, no framework:  python test_resolve_escalate.py
"""

from __future__ import annotations

from nodes.escalate import build_package, escalate_node
from nodes.resolve import resolve_node
from tools.action_tools import (
    create_escalation,
    grant_access,
    reset_password,
    retrigger_pipeline,
    unlock_account,
)


# --------------------------------------------------------------------------- #
# Action tools — defense in depth
# --------------------------------------------------------------------------- #
def test_reset_password_auto_for_owner():
    out = reset_password("u_1042")
    assert out["ok"] and out["temp_password"].startswith("OKTA-TMP-") and out["reset_link"]


def test_reset_password_unknown_user():
    out = reset_password("u_nope")
    assert out["ok"] is False


def test_unlock_account_auto():
    out = unlock_account("u_1042")
    assert out["ok"] and out["action"] == "unlock_account"


def test_grant_access_grafana_auto():
    out = grant_access("u_1031", "grafana")  # u_1031 lacks grafana initially
    assert out["ok"] and "grafana" in out["access"]


def test_grant_access_snowflake_refused():
    out = grant_access("u_1031", "snowflake_prod")
    assert out["ok"] is False and out["refused"] is True
    assert out["policy"]["authorization"] == "requires_approval"


def test_retrigger_pipeline_always_refused():
    out = retrigger_pipeline("nightly-etl")
    assert out["ok"] is False and out["refused"] is True  # policy is 'manual'


def test_create_escalation_routes_by_category():
    out = create_escalation({"category": "cross_system", "escalation_id": "ESC-TEST"})
    assert out["escalation_id"] == "ESC-TEST"
    assert out["queue"] == "platform-engineering" and out["eta"]


# --------------------------------------------------------------------------- #
# Package assembly (in code, from state)
# --------------------------------------------------------------------------- #
def _escalation_state() -> dict:
    return {
        "user_id": "u_1042",
        "user_context": {
            "user_id": "u_1042", "name": "Maya Chen", "team": "data-eng",
            "title": "Data Engineer", "location": "Chicago", "manager_id": "u_1005",
        },
        "issue_category": "access_request",
        "raw_problem": "I need prod Snowflake",
        "problem_summary": "Requests production Snowflake access.",
        "clarifications": [],
        "hypotheses": [{"hypothesis": "needs prod snowflake", "confidence": 0.8}],
        "evidence": [
            {"tool": "kb_search", "result": [{"kb_id": "kb_008", "title": "Snowflake access"}]},
            {"tool": "search_resolution_history", "result": [
                {"ticket_id": "tkt_3008", "status": "resolved", "summary": "prior snowflake grant"}]},
        ],
        "tools_called": ["check_policy(...)"],
        "confidence": 0.8,
        "decision_reason": "action 'grant_access' is NOT auto-authorized — authority",
        "proposed_action": {"action": "grant_access", "service_id": "snowflake_prod", "requester_user_id": "u_1042"},
    }


def test_build_package_maps_user_and_extracts_evidence():
    pkg = build_package(_escalation_state())
    assert pkg["user"] == {
        "user_id": "u_1042", "name": "Maya Chen", "department": "data-eng",
        "role": "Data Engineer", "location": "Chicago",
    }
    assert pkg["relevant_kb"] == [{"kb_id": "kb_008", "title": "Snowflake access"}]
    assert pkg["relevant_tickets"][0]["ticket_id"] == "tkt_3008"
    assert pkg["investigation"]["ranked_hypotheses"][0]["confidence"] == 0.8
    # Every schema field present:
    for k in ("escalation_id", "created_at", "category", "problem_summary",
              "conversation_excerpt", "attempted_actions", "reason_for_escalation",
              "recommended_next_step", "confidence"):
        assert k in pkg, f"missing package field {k}"


def test_recommended_next_step_lists_approvers_for_authority():
    pkg = build_package(_escalation_state())
    assert "is_approver" in pkg["recommended_next_step"]
    assert "u_1005" in pkg["recommended_next_step"]  # requester's manager


def test_conversation_excerpt_means_no_repeat():
    # The handoff carries the user's own words, so they never re-narrate.
    pkg = build_package(_escalation_state())
    assert "I need prod Snowflake" in pkg["conversation_excerpt"]


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
def test_resolve_node_executes_action():
    state = {
        "user_id": "u_1031",
        "decision": "resolve", "confidence": 0.85,
        "proposed_action": {"action": "grant_access", "service_id": "grafana", "requester_user_id": "u_1031"},
        "proposed_resolution": "Auto-grant Grafana.",
    }
    out = resolve_node(state)
    assert out["status"] == "resolved"
    assert out["resolution"]["type"] == "action"
    assert out["attempted_actions"][0]["result"]["ok"] is True
    assert "grafana" in out["user_message"].lower()


def test_resolve_node_failsafe_on_refusal():
    # If a non-auto action somehow reaches resolve, the tool refuses and we fail safe.
    state = {
        "user_id": "u_1031",
        "decision": "resolve", "confidence": 0.9,
        "proposed_action": {"action": "grant_access", "service_id": "snowflake_prod", "requester_user_id": "u_1031"},
    }
    out = resolve_node(state)
    assert out["status"] == "escalated"
    assert "refused" in out["decision_reason"].lower()


def test_escalate_node_builds_and_queues():
    out = escalate_node(_escalation_state())
    assert out["status"] == "escalated"
    pkg = out["escalation_package"]
    assert pkg["escalation_id"].startswith("ESC-")
    assert pkg["queue"] == "access-approvals" and pkg["eta"]
    assert pkg["escalation_id"] in out["user_message"]
    assert "won't need to repeat" in out["user_message"]


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
