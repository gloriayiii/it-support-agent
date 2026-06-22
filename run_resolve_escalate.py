"""
run_resolve_escalate.py
=======================
End-to-end verification for the closed flow: intake -> diagnose -> (tools) ->
decide -> resolve | escalate. For each scenario it prints the user-facing message,
the final state summary, and — for escalations — the FULL handoff package.

Also includes:
  * a GUARDRAIL test: calling grant_access(..., "snowflake_prod") directly and
    confirming the action tool itself refuses (defense in depth), and
  * a self-serve scenario exercising the no-action grounded-instructions path.

Mock by default (no API key needed): the LLM's decisions and any instructions are
scripted, but the action tools, the policy gate, and package assembly all run for
real. Reuses the five canonical scenarios from run_diagnose.

    python run_resolve_escalate.py
"""

from __future__ import annotations

import json

import nodes.intake as intake_mod
from graph import build_graph
from nodes.diagnose import DiagnoseStep, HypothesisItem, ToolCall
from nodes.intake import IssueClassification
from nodes.resolve import ResolutionInstructions
from run_diagnose import ScriptedClient, _scenarios
from state import new_state
from tools.action_tools import grant_access
from tools.read_tools import lookup_user


def _run(sc, *, resolution=None):
    client = ScriptedClient(sc["classification"], sc["steps"], resolution=resolution)
    intake_mod.get_client = lambda c=client: c
    app = build_graph(diagnose_client=client, resolve_client=client)
    return app.invoke(new_state(sc["user_id"], sc["problem"]), {"recursion_limit": 50})


def _print_outcome(sc, final):
    print("=" * 80)
    print("SCENARIO:", sc["name"])
    print(f"problem : {sc['problem']!r}")
    print("-" * 80)
    print("USER MESSAGE:\n  " + (final.get("user_message") or "").replace("\n", "\n  "))
    print(f"\nstatus={final.get('status')}  decision={final.get('decision')}")

    if final.get("status") == "resolved":
        res = final.get("resolution", {})
        print("RESOLUTION:", json.dumps(res, default=str, indent=2))
        if res.get("action") == "grant_access":
            fresh = lookup_user.invoke({"user_id": sc["user_id"]})
            print(f"  -> {sc['user_id']} access is now: {fresh.get('access')}")
    else:
        print("HANDOFF PACKAGE:")
        print(json.dumps(final.get("escalation_package", {}), default=str, indent=2))
    print()


def main() -> int:
    scenarios = _scenarios()

    # --- the five canonical scenarios ------------------------------------- #
    for sc in scenarios:
        _print_outcome(sc, _run(sc))

    # --- extra: self-serve resolution (no action, grounded in KB) --------- #
    self_serve = {
        "name": "Snowflake first-query-slow -> RESOLVE via grounded instructions (no action)",
        "user_id": "u_1051",
        "problem": "My first Snowflake query each morning is really slow.",
        "classification": IssueClassification(
            category="cross_system",
            problem_summary="User's first Snowflake query of the day is slow.",
            missing_info=[],
        ),
        "steps": [
            DiagnoseStep(
                thought="Sounds like the known warehouse auto-suspend behavior; check the KB.",
                hypothesis_being_tested="Warehouse auto-suspend causes first-query latency",
                hypotheses=[HypothesisItem(hypothesis="ANALYTICS_WH auto-suspends when idle", confidence=0.6)],
                action="call_tools",
                tool_calls=[ToolCall(tool="kb_search", query="snowflake first query slow warehouse suspended")],
                confidence=0.6, rationale="Find the documented self-serve fix.",
            ),
            DiagnoseStep(
                thought="kb_011 documents this as expected auto-suspend behavior; no action needed.",
                hypothesis_being_tested="Documented self-serve fix",
                hypotheses=[HypothesisItem(hypothesis="Warehouse auto-suspend (iss_snow_01); resumes on re-run", confidence=0.85)],
                action="decide", decision="resolve",
                proposed_resolution="Re-run the query; the warehouse auto-suspends when idle and resumes on first use (kb_011).",
                confidence=0.85, rationale="Documented, no write action required — user can self-serve.",
            ),
        ],
    }
    resolution = ResolutionInstructions(
        steps=[
            "Re-run your query — the first run wakes the warehouse.",
            "Wait a few seconds for ANALYTICS_WH to resume; subsequent queries will be fast.",
            "If it's still slow after resuming, reply and we'll dig deeper.",
        ],
        cited_kb_ids=["kb_011"],
        note=None,
    )
    _print_outcome(self_serve, _run(self_serve, resolution=resolution))

    # --- GUARDRAIL: action tool refuses a non-auto action, independent of routing #
    print("=" * 80)
    print("GUARDRAIL TEST: grant_access('u_1051', 'snowflake_prod') called DIRECTLY")
    print("-" * 80)
    refused = grant_access("u_1051", "snowflake_prod")
    print(json.dumps(refused, default=str, indent=2))
    assert refused["ok"] is False and refused.get("refused") is True, "guardrail must refuse!"
    granted = grant_access("u_1051", "grafana")  # contrast: low-risk auto succeeds
    print("\nContrast — grant_access('u_1051','grafana'):", granted["ok"], "->", granted.get("message"))
    print("\nGUARDRAIL: PASS (snowflake_prod refused, grafana allowed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
