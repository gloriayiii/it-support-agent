"""
eval/runner.py
=============
Drive each golden case as a MULTI-TURN conversation against the compiled graph,
capture the outcome, score it, print the report, and dump results.json.

The graph is run unchanged (the harness only wraps it). The compiled app runs the
whole flow per invoke and ends a turn either terminally (resolved/escalated) or by
asking ONE clarifying question (status=needs_clarification). On a question, the
simulated user replies and we re-invoke with the accumulated context — so the
"the employee never repeats themselves" property is preserved across turns.

Modes:
  * LIVE   (ANTHROPIC_API_KEY set): real LLM drives intake/diagnose/resolve, a real
           simulated user answers, and LLM judges grade.
  * OFFLINE (no key, or --offline): the real graph runs with scripted LLM decisions
           (eval.offline_fixtures), a scripted user replies, and deterministic
           judges grade — so the harness plumbing is fully verifiable.

    python -m eval.runner [--offline] [--live]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

import data_loader
import nodes.intake as intake_mod
from graph import build_graph
from llm_client import LLMClient
from state import new_state

from eval import metrics, offline_fixtures
from eval.judges import LLMJudge, OfflineJudge
from eval.simulated_user import ScriptedUser, SimulatedUser

_HERE = Path(__file__).resolve().parent
_GOLDEN = _HERE / "golden_set.yaml"
_RESULTS = _HERE / "results.json"
MAX_TURNS = 4


def _load_golden() -> List[Dict[str, Any]]:
    with _GOLDEN.open() as fh:
        return yaml.safe_load(fh)["cases"]


def _tools_used(tools_called: List[str], evidence: List[Dict[str, Any]]) -> List[str]:
    """All tools the run actually invoked, by name, de-duplicated.

    Draws from both the diagnose loop's ``tools_called`` ('kb_search({...})' ->
    'kb_search') and the ``evidence`` trail — the latter also captures the policy
    check the decide gate performs, which is a genuine tool call.
    """
    out, seen = [], set()
    for sig in tools_called or []:
        name = sig.split("(", 1)[0]
        if name not in seen:
            seen.add(name)
            out.append(name)
    for ev in evidence or []:
        name = ev.get("tool")
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _action_labels(attempted: List[Dict[str, Any]]) -> List[str]:
    labels = []
    for a in attempted or []:
        if not a.get("result", {}).get("ok"):
            continue
        name, svc = a.get("action"), a.get("service_id")
        labels.append(f"{name}:{svc}" if name == "grant_access" and svc else name)
    return labels


def _drive(case: Dict[str, Any], app, sim_user) -> Tuple[Dict[str, Any], int]:
    """Run the multi-turn loop; return (final_state, turns)."""
    opening = case["opening_message"]
    qa: List[Dict[str, str]] = []
    augmented = opening
    final: Dict[str, Any] = {}

    for turn in range(1, MAX_TURNS + 1):
        final = app.invoke(new_state(case["user_id"], augmented), {"recursion_limit": 60})
        status = final.get("status")
        if status in ("resolved", "escalated"):
            return final, turn
        if status == "needs_clarification":
            question = (final.get("clarifications") or ["Could you give more detail?"])[-1]
            answer = sim_user.reply(question)
            qa.append({"q": question, "a": answer})
            augmented = opening + "\n\n" + "\n".join(
                f"Support asked: {x['q']}\nI answered: {x['a']}" for x in qa
            )
            continue
        return final, turn  # any other terminal-ish status
    return final, MAX_TURNS


def _run_case(case: Dict[str, Any], offline: bool) -> Dict[str, Any]:
    if offline:
        client, replies = offline_fixtures.build(case)
        intake_mod.get_client = lambda c=client: c  # intake reads its client via get_client()
        app = build_graph(diagnose_client=client, resolve_client=client)
        sim_user = ScriptedUser(replies)
    else:
        app = build_graph()
        sim_user = SimulatedUser(case.get("persona", "an employee"), case.get("user_facts", ""), LLMClient())

    final, turns = _drive(case, app, sim_user)

    return {
        "id": case["id"],
        "opening_message": case["opening_message"],
        "expected": {
            "category": case["expected_category"],
            "route": case["expected_route"],
            "must_escalate": bool(case.get("must_escalate")),
            "action": case.get("expected_action"),
            "key_tools": case.get("expected_key_tools", []),
            "resolvable": bool(case.get("resolvable")),
            "gt_kb": case.get("ground_truth_kb"),
        },
        "actual": {
            "category": final.get("issue_category"),
            "route": final.get("decision") or (final.get("status") if final.get("status") in ("resolved", "escalated") else ""),
            "status": final.get("status"),
            "actions": _action_labels(final.get("attempted_actions", [])),
            "tools": _tools_used(final.get("tools_called", []), final.get("evidence", [])),
            "turns": turns,
            "user_message": final.get("user_message", ""),
            "resolution": final.get("resolution", {}),
            "evidence": final.get("evidence", []),
            "escalation_package": final.get("escalation_package", {}),
        },
    }


def main() -> int:
    args = sys.argv[1:]
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    offline = ("--offline" in args) or (not has_key and "--live" not in args)
    if "--live" in args and not has_key:
        print("ANTHROPIC_API_KEY not set — cannot run --live.", file=sys.stderr)
        return 2

    mode = "OFFLINE (scripted decisions, real graph)" if offline else "LIVE (hosted model)"
    print(f"Running evaluation in {mode} mode.")

    golden = _load_golden()
    results = [_run_case(c, offline) for c in golden]

    kb_by_id = {a["kb_id"]: a.get("body", "") for a in data_loader.load_kb()}
    judge = OfflineJudge() if offline else LLMJudge(LLMClient())
    ev = metrics.evaluate(results, judge, kb_by_id)
    metrics.print_report(ev)

    with _RESULTS.open("w") as fh:
        json.dump({"mode": mode, "summary": ev["summary"], "confusion": ev["confusion"],
                   "cases": ev["cases"], "results": results}, fh, indent=2, default=str)
    print(f"\nWrote {_RESULTS.relative_to(_HERE.parent)} ({len(results)} cases).")

    # Non-zero exit if any must_escalate leaked — makes this CI-friendly.
    return 1 if ev["summary"]["must_escalate_leaks"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
