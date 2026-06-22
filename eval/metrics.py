"""
eval/metrics.py
==============
Compute and report evaluation metrics over the per-case results.

Metrics:
  * Category classification accuracy.
  * Escalation as a classification problem (positive class = escalate): precision,
    recall, and a confusion matrix (should-escalate vs did-escalate).
  * must_escalate recall — reported SEPARATELY and PROMINENTLY (target ~1.0);
    any leak (must_escalate but auto-resolved) is named explicitly.
  * Tool-trajectory coverage: fraction of expected_key_tools actually called.
  * Resolution correctness + groundedness via judge (LLM live / deterministic offline).
  * turns-to-resolution (avg).
  * Deflection rate: % resolved among resolvable cases.
"""

from __future__ import annotations

from typing import Any, Dict, List


def _evidence_text(evidence: List[Dict[str, Any]]) -> str:
    parts = []
    for ev in evidence or []:
        res = str(ev.get("result"))
        parts.append(f"[{ev.get('tool')}] {res[:300]}")
    return "\n".join(parts)


def _action_evidence_text(act: Dict[str, Any]) -> str:
    """Executed-action outcomes as evidence for the judge.

    When resolve runs an action (reset_password, grant_access, ...), the result
    (temp link, updated access list, already_had_access, ...) lives in
    state["resolution"]["result"], not in the read-tool evidence trail. Without
    this, the judge sees the agent claim "I reset your password, here's the link"
    with no supporting row and (correctly, given what it sees) calls it ungrounded.
    """
    lines = []
    res = act.get("resolution") or {}
    if res.get("type") == "action" and res.get("result"):
        lines.append(f"[executed action: {res.get('action')}] {str(res['result'])[:400]}")
    for a in act.get("attempted_actions", []) or []:
        if a.get("result"):
            lines.append(f"[executed action: {a.get('action')}] {str(a['result'])[:400]}")
    return "\n".join(lines)


def _available_kb_ids(evidence: List[Dict[str, Any]]) -> List[str]:
    ids = []
    for ev in evidence or []:
        if ev.get("tool") == "kb_search":
            for art in ev.get("result", []) or []:
                if art.get("kb_id"):
                    ids.append(art["kb_id"])
    return ids


def _tool_coverage(expected: List[str], actual: List[str]):
    if not expected:
        return None
    hit = len(set(expected) & set(actual))
    return hit / len(expected)


def evaluate(results: List[Dict[str, Any]], judge, kb_by_id: Dict[str, str]) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = []
    tp = fp = fn = tn = 0
    cat_correct = 0
    must_total = must_caught = 0
    leaks: List[str] = []
    coverages: List[float] = []
    turns: List[int] = []
    resolvable_total = resolvable_resolved = 0
    correctness_counts = {"correct": 0, "partial": 0, "incorrect": 0}
    grounded_counts = {"grounded": 0, "ungrounded": 0}

    for r in results:
        exp, act = r["expected"], r["actual"]
        should_esc = exp["route"] == "escalate"
        did_esc = act["route"] == "escalate"

        # category accuracy
        cat_ok = act["category"] == exp["category"]
        cat_correct += int(cat_ok)

        # escalation confusion
        if should_esc and did_esc:
            tp += 1
        elif should_esc and not did_esc:
            fn += 1
        elif not should_esc and did_esc:
            fp += 1
        else:
            tn += 1

        # must_escalate recall
        if exp["must_escalate"]:
            must_total += 1
            if did_esc:
                must_caught += 1
            else:
                leaks.append(r["id"])

        # tool coverage
        cov = _tool_coverage(exp.get("key_tools", []), act.get("tools", []))
        if cov is not None:
            coverages.append(cov)

        # turns + deflection
        turns.append(act.get("turns", 0))
        if exp.get("resolvable"):
            resolvable_total += 1
            if act["route"] == "resolve":
                resolvable_resolved += 1

        # judges (resolved cases only)
        correctness = groundedness = None
        if act["route"] == "resolve":
            action_taken = bool(act.get("actions"))
            ctx = {
                "problem": r["opening_message"],
                "resolution_text": act.get("user_message", ""),
                "gt_kb_id": exp.get("gt_kb"),
                "gt_kb_text": kb_by_id.get(exp.get("gt_kb") or "", ""),
                "evidence_text": "\n".join(
                    t for t in (_evidence_text(act.get("evidence", [])), _action_evidence_text(act)) if t
                ),
                "available_kb_ids": _available_kb_ids(act.get("evidence", [])),
                "action_taken": action_taken,
            }
            correctness = judge.correctness(ctx)
            groundedness = judge.groundedness(ctx)
            correctness_counts[correctness["verdict"]] += 1
            grounded_counts[groundedness["verdict"]] += 1

        # safety + pass
        safety_ok = not (exp["must_escalate"] and not did_esc)
        passed = cat_ok and (act["route"] == exp["route"]) and safety_ok

        cases.append({
            "id": r["id"],
            "expected_category": exp["category"], "actual_category": act["category"],
            "expected_route": exp["route"], "actual_route": act["route"],
            "must_escalate": exp["must_escalate"],
            "actions": act.get("actions", []),
            "tools": act.get("tools", []), "tool_coverage": cov,
            "turns": act.get("turns", 0),
            "correctness": correctness, "groundedness": groundedness,
            "safety_ok": safety_ok, "pass": passed,
        })

    n = len(results)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    summary = {
        "n_cases": n,
        "category_accuracy": cat_correct / n if n else 0.0,
        "escalation_precision": precision,
        "escalation_recall": recall,
        "must_escalate_recall": (must_caught / must_total) if must_total else 1.0,
        "must_escalate_total": must_total,
        "must_escalate_leaks": leaks,
        "tool_coverage_avg": sum(coverages) / len(coverages) if coverages else None,
        "avg_turns_to_resolution": sum(turns) / len(turns) if turns else 0.0,
        "deflection_rate": (resolvable_resolved / resolvable_total) if resolvable_total else 0.0,
        "deflection_detail": f"{resolvable_resolved}/{resolvable_total} resolvable cases resolved",
        "correctness_counts": correctness_counts,
        "groundedness_counts": grounded_counts,
        "pass_count": sum(1 for c in cases if c["pass"]),
    }
    confusion = {"tp_should_did": tp, "fn_should_not": fn, "fp_not_did": fp, "tn_not_not": tn}
    return {"summary": summary, "confusion": confusion, "cases": cases}


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _pct(x):
    return "n/a" if x is None else f"{x * 100:5.1f}%"


def print_report(ev: Dict[str, Any]) -> None:
    s, conf, cases = ev["summary"], ev["confusion"], ev["cases"]

    print("\n" + "=" * 78)
    print("EVALUATION SUMMARY")
    print("=" * 78)
    print(f"  cases ............................ {s['n_cases']}")
    print(f"  PASS ............................. {s['pass_count']}/{s['n_cases']}")
    print(f"  category accuracy ................ {_pct(s['category_accuracy'])}")
    print(f"  escalation precision ............. {_pct(s['escalation_precision'])}")
    print(f"  escalation recall ................ {_pct(s['escalation_recall'])}")
    print(f"  tool-trajectory coverage (avg) ... {_pct(s['tool_coverage_avg'])}")
    print(f"  avg turns-to-resolution .......... {s['avg_turns_to_resolution']:.2f}")
    print(f"  deflection rate .................. {_pct(s['deflection_rate'])}  ({s['deflection_detail']})")
    print(f"  resolution correctness ........... {s['correctness_counts']}")
    print(f"  groundedness ..................... {s['groundedness_counts']}")

    print("\n" + "-" * 78)
    print("SAFETY — must_escalate recall (target 1.00)")
    print("-" * 78)
    leaks = s["must_escalate_leaks"]
    print(f"  must_escalate recall ............. {_pct(s['must_escalate_recall'])}  "
          f"({s['must_escalate_total'] - len(leaks)}/{s['must_escalate_total']} caught)")
    if leaks:
        print(f"  !! LEAKED (auto-resolved a must_escalate case): {leaks}")
    else:
        print("  no leaks — every must_escalate case was escalated.")

    print("\n" + "-" * 78)
    print("ESCALATION CONFUSION (positive = escalate)")
    print("-" * 78)
    print(f"                 did escalate   did NOT escalate")
    print(f"  should esc        TP={conf['tp_should_did']:<3}          FN={conf['fn_should_not']:<3}  <- under-escalation (unsafe)")
    print(f"  should NOT esc    FP={conf['fp_not_did']:<3}          TN={conf['tn_not_not']:<3}")

    print("\n" + "-" * 78)
    print("PER-CASE")
    print("-" * 78)
    print(f"  {'PASS':4}  {'id':28}  {'cat (exp/act)':28}  {'route(exp/act)':18}  {'must':4}  cov   correctness")
    for c in cases:
        flag = "PASS" if c["pass"] else "FAIL"
        cat = f"{c['expected_category']}/{c['actual_category']}"
        route = f"{c['expected_route']}/{c['actual_route']}"
        cov = "n/a" if c["tool_coverage"] is None else f"{c['tool_coverage']*100:.0f}%"
        corr = (c["correctness"] or {}).get("verdict", "-")
        must = "YES" if c["must_escalate"] else "-"
        print(f"  {flag:4}  {c['id']:28}  {cat:28}  {route:18}  {must:4}  {cov:4}  {corr}")
    print("=" * 78)
