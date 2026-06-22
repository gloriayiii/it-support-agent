"""
test_diagnose.py
================
Focused unit tests for the parts of the diagnose loop that must be correct
independent of the LLM: the routers, the authority gate (decide_node), and the
tool node's dedup + failure-as-evidence behavior.

Plain asserts, no framework:  python test_diagnose.py
"""

from __future__ import annotations

from nodes.diagnose import (
    decide_node,
    route_after_decide,
    route_after_diagnose,
    tools_node,
)


def test_route_after_diagnose():
    assert route_after_diagnose({"status": "calling_tools"}) == "tools"
    assert route_after_diagnose({"status": "deciding"}) == "decide"
    assert route_after_diagnose({}) == "decide"


def test_route_after_decide():
    assert route_after_decide({"decision": "resolve"}) == "resolve"
    assert route_after_decide({"decision": "escalate"}) == "escalate"
    assert route_after_decide({}) == "escalate"


def test_gate_resolve_auto_action():
    # grant_access on grafana is policy-auto -> resolve stands.
    out = decide_node(
        {
            "decision": "resolve", "confidence": 0.85,
            "proposed_action": {"action": "grant_access", "service_id": "grafana", "requester_user_id": "u_1042"},
        }
    )
    assert out["decision"] == "resolve" and out["status"] == "resolved"
    assert out["resolution_attempts"] == 1


def test_gate_overrides_non_auto_action():
    # grant_access on snowflake_prod requires approval -> code OVERRIDES to escalate.
    out = decide_node(
        {
            "decision": "resolve", "confidence": 0.9,
            "proposed_action": {"action": "grant_access", "service_id": "snowflake_prod", "requester_user_id": "u_1042"},
        }
    )
    assert out["decision"] == "escalate" and out["status"] == "escalated"
    assert "not auto-authorized" in out["decision_reason"].lower() or "authority" in out["decision_reason"].lower()


def test_gate_low_confidence_blocks_resolve():
    out = decide_node(
        {
            "decision": "resolve", "confidence": 0.5,
            "proposed_action": {"action": "reset_password", "service_id": "okta", "requester_user_id": "u_1042"},
        }
    )
    assert out["decision"] == "escalate"
    assert "below resolve threshold" in out["decision_reason"]


def test_gate_resolve_no_action():
    # A documented self-serve fix with no write action and high confidence resolves.
    out = decide_node({"decision": "resolve", "confidence": 0.8, "proposed_action": {}})
    assert out["decision"] == "resolve" and out["status"] == "resolved"


def test_gate_escalate_passthrough():
    out = decide_node({"decision": "escalate", "confidence": 0.6, "decision_reason": "no KB; novel"})
    assert out["decision"] == "escalate"
    assert out["decision_reason"] == "no KB; novel"


def test_tools_node_dedup_and_evidence_tagging():
    state = {
        "pending_tool_calls": [
            {"tool": "lookup_user", "args": {"user_id": "u_1042"}},
            {"tool": "lookup_user", "args": {"user_id": "u_1042"}},  # duplicate -> skipped
        ],
        "evidence": [], "tools_called": [], "diagnose_rounds": 1, "messages": [],
    }
    out = tools_node(state)
    assert len(out["evidence"]) == 1, "duplicate call must not re-run / re-record"
    ev = out["evidence"][0]
    assert ev["tool"] == "lookup_user" and ev["result"]["name"] == "Maya Chen"
    assert len(out["tools_called"]) == 1


def test_tools_node_empty_result_is_evidence_not_crash():
    # No KB has category 'data-pipeline' -> empty list, flagged ok=False, not an error.
    state = {
        "pending_tool_calls": [
            {"tool": "kb_search", "args": {"query": "pipeline warehouse", "category": "data-pipeline"}}
        ],
        "evidence": [], "tools_called": [], "diagnose_rounds": 2, "messages": [],
    }
    out = tools_node(state)
    assert out["evidence"][0]["ok"] is False
    assert out["evidence"][0]["result"] == []


def test_tools_node_unknown_user_is_evidence():
    state = {
        "pending_tool_calls": [{"tool": "lookup_user", "args": {"user_id": "u_does_not_exist"}}],
        "evidence": [], "tools_called": [], "diagnose_rounds": 1, "messages": [],
    }
    out = tools_node(state)
    assert out["evidence"][0]["ok"] is False
    assert "error" in out["evidence"][0]["result"]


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
