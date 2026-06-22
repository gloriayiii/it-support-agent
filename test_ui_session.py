"""
test_ui_session.py
==================
Headless verification of the web UI's control logic: the interactive graph's
pause/resume (interrupt + checkpointer), thread management, and the trace /
confirmation / package surfaced to the view — all without a browser or API key
(the agent's LLM decisions are scripted; the graph, tools, and policy gate run
for real).

    python test_ui_session.py
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver

import nodes.intake as intake_mod
from eval import offline_fixtures
from graph import build_graph
from ui_session import AgentSession


def _session_for(case_id: str, user_id: str) -> AgentSession:
    client, _ = offline_fixtures.build({"id": case_id, "user_id": user_id})
    intake_mod.get_client = lambda c=client: c
    app = build_graph(interactive=True, checkpointer=MemorySaver(),
                      diagnose_client=client, resolve_client=client)
    return AgentSession(user_id, app=app)


def test_clarify_pause_then_resume_resolves():
    s = _session_for("vague_login", "u_1022")
    t1 = s.send("Hi, I can't log in. Help?")
    assert t1.interrupted is True and t1.status == "needs_clarification"
    assert t1.message and "?" in t1.message            # a real question was asked
    assert s.awaiting is True
    t2 = s.send("It's Okta — it says my account is locked.")
    assert t2.interrupted is False and t2.status == "resolved"
    assert t2.confirmation and "reset_password" in t2.confirmation
    assert s.awaiting is False


def test_resolve_action_confirmation():
    s = _session_for("grafana_access", "u_1042")
    t = s.send("I need access to the Grafana dashboards.")
    assert t.status == "resolved"
    assert t.confirmation == "grant_access:grafana executed for u_1042"
    assert "check_policy" in t.trace["tools_called"]


def test_escalate_renders_package_authority():
    s = _session_for("snowflake_prod_request", "u_1042")
    t = s.send("I need access to production Snowflake.")
    assert t.status == "escalated"
    assert t.package and t.package["escalation_id"].startswith("ESC-")
    assert "is_approver" in t.package["recommended_next_step"]


def test_out_of_scope_does_not_crash():
    s = _session_for("out_of_scope_chair", "u_1042")
    t = s.send("My office chair is broken and needs replacing.")
    assert t.status == "escalated" and t.package is not None


def test_pipeline_empty_tool_result_no_crash():
    # kb_search returns [] mid-investigation; must still escalate cleanly.
    s = _session_for("pipeline_failure", "u_1042")
    t = s.send("Our nightly pipeline keeps failing since last Friday.")
    assert t.status == "escalated"
    assert any(not tl["ok"] for tl in t.trace["tools"])  # the empty KB hit is visible in the trace


def test_empty_input_handled():
    s = _session_for("grafana_access", "u_1042")
    t = s.send("   ")
    assert t.status == "empty" and "Please type" in t.message


def test_new_conversation_resets_thread():
    s = _session_for("vague_login", "u_1022")
    s.send("can't log in")
    assert s.awaiting is True
    s.new_conversation()
    assert s.awaiting is False and s.thread_id is None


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
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
