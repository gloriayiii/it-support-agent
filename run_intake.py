"""
run_intake.py
=============
Manual verification harness for the intake node.

Runs intake (through the compiled graph) for a user_id + problem string and prints
the resulting state. With no arguments it runs the four canonical scenarios and
checks each lands in the expected category.

Usage:
    python run_intake.py                          # run the 4 built-in cases
    python run_intake.py u_1042 "I can't log in"  # run a single ad-hoc case

Requires ANTHROPIC_API_KEY to be set (intake makes one LLM classification call).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Optional

from graph import app
from state import new_state

# (user_id, problem, expected_category)
CASES = [
    ("u_1042", "I can't log into Okta, password reset didn't help", "account_login"),
    ("u_1042", "I need access to the Grafana dashboards", "access_request"),
    ("u_1042", "our pipeline keeps failing since last Friday", "cross_system"),
    ("u_1042", "my office chair is broken", "out_of_scope"),
]

# Fields worth showing for intake verification.
_SHOW = [
    "user_id",
    "issue_category",
    "status",
    "problem_summary",
    "clarifications",
    "user_context",
]


def _print_state(state: dict) -> None:
    view = {k: state.get(k) for k in _SHOW}
    print(json.dumps(view, indent=2, default=str))


def run_one(user_id: str, problem: str, expected: Optional[str] = None) -> bool:
    print("=" * 72)
    print(f"user_id={user_id}  problem={problem!r}")
    print("-" * 72)
    final = app.invoke(new_state(user_id, problem))
    _print_state(final)

    if expected is not None:
        ok = final.get("issue_category") == expected
        ctx_ok = bool(final.get("user_context")) and "error" not in final["user_context"]
        print(
            f"\n  category: got '{final.get('issue_category')}', expected '{expected}' "
            f"-> {'PASS' if ok else 'FAIL'}"
        )
        print(f"  user_context populated: {'PASS' if ctx_ok else 'FAIL'}")
        return ok and ctx_ok
    return True


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ANTHROPIC_API_KEY is not set — intake's classification call cannot run.\n"
            "Set it and re-run:  export ANTHROPIC_API_KEY=sk-ant-...",
            file=sys.stderr,
        )
        return 2

    if len(sys.argv) >= 3:
        run_one(sys.argv[1], sys.argv[2])
        return 0

    results = [run_one(uid, prob, exp) for uid, prob, exp in CASES]
    print("=" * 72)
    passed = sum(results)
    print(f"RESULT: {passed}/{len(results)} cases passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
