# IT Support Agent

A conversational, **agentic** first-line IT support agent. It runs a multi-turn
diagnosis over real data sources, **auto-resolves** low-risk issues (password
reset, low-risk access grants), and **escalates** the rest to a human with a
complete, code-assembled handoff package — so the employee never repeats
themselves.

Built on **LangGraph** (explicit state graph) with an LLM diagnose loop, a
**code-enforced** policy gate for every action, an evaluation harness (golden set
+ LLM-as-judge), and a Streamlit chat UI.

```
intake ──(needs clarification)──> ask user ──┐
       ──(out of scope)─────────> escalate   │ (resume)
       ──(otherwise)────────────> diagnose <──┘
                                     │  ↑ tools (read-only)
                                     └──┴─> decide ──> resolve | escalate
```

---

## Setup

Requires **Python 3.10+**.

```bash
cd it-support-agent

# 1. (recommended) a virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. set your model API key (needed to actually run the agent / UI live)
export ANTHROPIC_API_KEY=sk-ant-...
```

The model is configured in one place — `llm_client.py` (`MODEL = "claude-opus-4-8"`).

> **No key?** The data layer, all unit tests, and the evaluation harness run
> **offline** (the graph runs for real with scripted model decisions). Only the
> live agent and the live UI need a key.

---

## Run

### Verify the data layer (no key)
```bash
python data_loader.py          # loads all sources, asserts integrity, prints summary
```

### Drive the agent end-to-end
Each script prints the user-facing message, the reasoning trace, and (for
escalations) the full handoff package.

```bash
# Intake only — classifies 4 sample problems (LIVE, needs API key)
python run_intake.py
python run_intake.py u_1042 "I can't log into Okta"      # single ad-hoc case

# Diagnose loop — 5 canonical scenarios
python run_diagnose.py --mock      # offline: scripted decisions, real graph/tools
python run_diagnose.py --real      # LIVE: real model (needs API key)

# Full flow incl. resolve/escalate + the action guardrail test (offline, no key)
python run_resolve_escalate.py
```

### Web chat UI
```bash
python -m streamlit run app.py
```
Then open the printed `http://127.0.0.1:8501` URL. Pick a mock identity (stands in
for SSO), then chat. The reasoning panel shows hypotheses, tools + results, and
the route decision per turn; resolves show a confirmation chip; escalations render
the handoff package.

> Use **`python -m streamlit run app.py`** (the bare `streamlit` console script is
> broken in some Anaconda installs). The live UI needs `ANTHROPIC_API_KEY`; it
> boots without one but will show an error when you send a message.

---

## Test

### Unit tests (offline, no key) — fast
```bash
python test_diagnose.py          # diagnose routers + authority gate + tool node
python test_resolve_escalate.py  # action tools (policy refusal) + handoff package
python test_ui_session.py        # UI pause/resume (interrupt) + trace/package
```

### Evaluation harness
Scores the agent against a labeled golden set: category accuracy, escalation
precision/recall (with **must_escalate recall** called out separately), tool
trajectory, LLM-judge correctness + groundedness, turns-to-resolution, and
deflection rate. Writes `eval/results.json` and exits non-zero if any
`must_escalate` case leaks.

```bash
python -m eval.runner            # OFFLINE: real graph, scripted decisions, deterministic judges
python -m eval.runner --live     # LIVE: real model + LLM judges (needs API key)
```

### One-shot: everything offline
```bash
python data_loader.py && \
python test_diagnose.py && python test_resolve_escalate.py && python test_ui_session.py && \
python -m eval.runner
```

---

## Layout

```
it-support-agent/
├── data/                      # static, reproducible synthetic data (source of truth)
│   ├── users.json             # 12 users · services.json (7) · change_log · resolution_history
│   ├── policy.json            # action authorization rules (the guardrail)
│   ├── kb/                    # 20 runbooks (YAML frontmatter)
│   └── README.md              # edge-case + demo-scenario map
├── data_loader.py             # loaders + integrity validation
├── llm_client.py              # thin model wrapper (one place to swap the model)
├── state.py                   # ConversationState (LangGraph graph state)
├── tools/
│   ├── read_tools.py          # 5 read-only tools (kb_search, check_*, lookup_user, ...)
│   └── action_tools.py        # write actions; each re-checks policy (defense in depth)
├── nodes/                     # intake · diagnose · resolve · escalate
├── graph.py                   # the compiled LangGraph (+ interactive interrupt wiring)
├── app.py / ui_session.py     # Streamlit chat UI + its headless controller
├── eval/                      # golden_set.yaml · runner · metrics · judges · simulated_user
├── run_*.py                   # end-to-end demo drivers
└── test_*.py                  # unit tests
```

---

## What it's built to exercise

Three in-scope problem classes (each a different agent behavior) plus three
embedded edge cases — full map in `data/README.md`:

1. **Login / password** → owner password reset **auto-executes**.
2. **Access request** → `grafana` auto-grants; `snowflake_prod` **requires
   approval → escalates** (authority enforced in `policy.json` + code, not the prompt).
3. **Cross-system failure** → pipeline broken since the Friday maintenance,
   solvable only by correlating `jenkins(degraded)` + `chg_2031` + the user's team,
   with **no** single KB — so the agent reasons and escalates rather than fabricating.

Edge cases: **A** missing KB · **B** status-vs-reports conflict · **C** correlation
chain.
