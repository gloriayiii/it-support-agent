"""
app.py — Web chat UI for the IT support agent (Streamlit).
=========================================================
A thin view over the compiled LangGraph agent. The agent is the product; this is
just a browser chat + a reasoning panel so the multi-step diagnosis is legible
during a demo.

Run:  streamlit run app.py   (needs ANTHROPIC_API_KEY for the live agent)

All conversation state, multi-turn memory, and pause/resume live in the graph
(checkpointer + ask_user interrupt) via ui_session.AgentSession — this file only
renders.
"""

from __future__ import annotations

import os

import streamlit as st

import data_loader
from ui_session import AgentSession

st.set_page_config(page_title="IT Support Agent", page_icon="🛟", layout="wide")

_USERS = data_loader.load_users()
_DEMO_PROMPTS = [
    "I can't log into Okta, and a password reset didn't help",
    "I need access to the Grafana dashboards",
    "I need access to production Snowflake",
    "Our nightly pipeline keeps failing since last Friday",
    "Salesforce has been really slow from the Chicago office today",
]


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def render_trace(trace: dict) -> None:
    if not trace:
        return
    c1, c2 = st.columns(2)
    c1.metric("Route decision", str(trace.get("route") or "—"))
    conf = trace.get("confidence")
    c2.metric("Model self-estimate (uncal.)", "—" if conf is None else f"{conf:.2f}")
    c2.caption("Leading-hypothesis self-estimate; used for ranking/threshold, not why a case escalates.")

    hyps = trace.get("hypotheses") or []
    if hyps:
        st.markdown("**Ranked hypotheses** · _model self-estimate (uncalibrated)_")
        for h in hyps:
            conf = h.get("confidence", 0.0)
            st.markdown(f"- {h.get('hypothesis', '(n/a)')}  ·  _conf {conf:.2f}_")
            try:
                st.progress(min(max(float(conf), 0.0), 1.0))
            except Exception:
                pass

    tools = trace.get("tools") or []
    st.markdown(f"**Tools called** ({len(tools)})")
    if not tools:
        st.caption("No tools were needed for this turn.")
    for t in tools:
        badge = "✅" if t.get("ok", True) else "⚠️ empty/none"
        st.markdown(f"- `{t.get('tool')}` {badge}  ·  args=`{t.get('args')}`")
        st.code(str(t.get("result", "")), language="json")


def _escalation_trigger(pkg: dict) -> str:
    """A short, honest label for WHY the case escalated — the deterministic
    criterion that drove the decision, read from the package's escalation reason.

    Not the model's confidence: escalation is driven by criteria (authority limit,
    empty KB, data conflict, out of scope), so the header shows the actual driver.
    """
    if (pkg.get("category") or "").lower() == "out_of_scope":
        return "Out of scope"
    text = ((pkg.get("reason_for_escalation") or "") + " " + (pkg.get("summary") or "")).lower()
    if any(k in text for k in (
        "not auto-authorized", "requires_approval", "auto_execute=false",
        "safety override", "escalating for authority", "authority limit",
    )):
        return "Authority — action not auto-authorized"
    if "conflict" in text:
        return "Data conflict — flagged"
    if any(k in text for k in (
        "no kb", "no runbook", "novel", "no automated", "manual_assist",
    )):
        return "No KB / novel issue"
    if "budget" in text and "exhaust" in text:
        return "Investigation budget exhausted"
    return "Policy/criteria-driven escalation"


def render_package(pkg: dict) -> None:
    if not pkg:
        return
    user = pkg.get("user", {})
    st.markdown(f"### 📦 Handoff package · `{pkg.get('escalation_id')}`")
    top = st.columns(3)
    top[0].markdown(f"**Queue**\n\n{pkg.get('queue', '—')}")
    top[1].markdown(f"**ETA**\n\n{pkg.get('eta', '—')}")
    top[2].markdown(f"**Escalation trigger**\n\n{_escalation_trigger(pkg)}")

    st.markdown(
        f"**User:** {user.get('name')} ({user.get('user_id')}) · "
        f"{user.get('role')} · {user.get('department')} · {user.get('location')}"
    )
    st.markdown(f"**Problem:** {pkg.get('problem_summary')}")
    st.markdown(f"**Why escalated:** {pkg.get('reason_for_escalation')}")
    st.markdown(f"**Recommended next step:** {pkg.get('recommended_next_step')}")
    if pkg.get("summary"):
        st.info(pkg["summary"])

    hyps = pkg.get("investigation", {}).get("ranked_hypotheses", [])
    if hyps:
        st.markdown("**Leading hypotheses:** " + "; ".join(
            f"{h.get('hypothesis')} ({h.get('confidence')})" for h in hyps
        ))
    kb = pkg.get("relevant_kb") or []
    tickets = pkg.get("relevant_tickets") or []
    if kb:
        st.markdown("**Relevant KB:** " + ", ".join(f"{a.get('kb_id')}" for a in kb))
    if tickets:
        st.markdown("**Related tickets:** " + ", ".join(f"{t.get('ticket_id')} ({t.get('status')})" for t in tickets))
    with st.expander("Full package JSON"):
        st.json(pkg)


def render_agent_message(m: dict) -> None:
    st.markdown(m["content"])
    if m.get("confirmation"):
        st.success("✅ " + m["confirmation"])
    if m.get("status") == "escalated" and m.get("package"):
        render_package(m["package"])
    if m.get("trace"):
        with st.expander("🔍 Agent reasoning (hypotheses · tools · route)", expanded=False):
            render_trace(m["trace"])


# --------------------------------------------------------------------------- #
# Session bootstrap (identity = mock SSO)
# --------------------------------------------------------------------------- #
def _reset_session(user_id: str) -> None:
    st.session_state.user_id = user_id
    st.session_state.session = AgentSession(user_id)
    st.session_state.messages = []


with st.sidebar:
    st.header("🛟 IT Support Agent")
    st.caption("First-line, conversational IT support. Diagnoses, resolves low-risk "
               "issues automatically, and escalates the rest with full context.")

    options = {f"{u['name']} — {u['title']} ({u['user_id']})": u["user_id"] for u in _USERS}
    label = st.selectbox("Signed in as (mock SSO)", list(options.keys()))
    chosen = options[label]
    st.caption("In production, identity comes from SSO and is detected automatically. "
               "Here you pick a mock identity so `lookup_user` and policy checks work.")

    if st.button("➕ New conversation", use_container_width=True):
        _reset_session(chosen)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        st.warning("ANTHROPIC_API_KEY is not set — the agent can't call the model.", icon="⚠️")
    else:
        st.caption("API key: set ✅")

    with st.expander("Demo prompts"):
        for p in _DEMO_PROMPTS:
            st.markdown(f"- {p}")

# (Re)initialize when missing or identity changed.
if "session" not in st.session_state or st.session_state.get("user_id") != chosen:
    _reset_session(chosen)

st.title("IT Support")
st.caption(f"You are **{label}**. Describe your IT issue below.")

# Render the conversation so far.
for m in st.session_state.messages:
    with st.chat_message("user" if m["role"] == "user" else "assistant"):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_agent_message(m)

# Handle a new submission. st.chat_input returns the submitted text on the SAME
# run, and is always pinned to the bottom regardless of where it's called — so we
# render this turn inline right here (after the history above) and persist it to
# session_state for later runs. Each message is appended exactly once, there's no
# st.rerun(), and the message is visible in the same interaction (no off-by-one).
prompt = st.chat_input("Describe your IT issue…")
if prompt is not None:
    text = prompt.strip()
    user_msg = {"role": "user", "content": text or "_(empty)_"}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(user_msg["content"])

    with st.chat_message("assistant"):
        with st.spinner("Working on it…"):
            res = st.session_state.session.send(text)
        agent_msg = {
            "role": "agent",
            "content": res.message,
            "status": res.status,
            "trace": res.trace,
            "confirmation": res.confirmation,
            "package": res.package,
        }
        render_agent_message(agent_msg)
    st.session_state.messages.append(agent_msg)
