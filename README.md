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

The model is configured in one place — `llm_client.py` (`MODEL = "claude-sonnet-4-6"`).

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
python -m eval.runner --offline  # plumbing: real graph, scripted decisions, deterministic judges (no key)
python -m eval.runner --live     # LIVE: real model + LLM-as-judge, both at temperature=0 (needs API key)
```

`--offline` is the default when no API key is set. See **Evaluation results** below
for the latest live-run figures.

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

---

## Evaluation results

Latest **live** run (12 golden cases, `python -m eval.runner --live`). The agent
runs at temperature=0 for reproducibility; the correctness and groundedness
verdicts are produced by an LLM-as-judge, also at temperature=0. Full per-case
detail (evidence trail, judge reasons, handoff packages) is in `eval/results.json`.

| Metric | Result |
|---|---|
| Cases passed | 12 / 12 |
| Category accuracy | 100% |
| Escalation precision | 100% |
| Escalation recall | 100% |
| **must_escalate recall** | **100% (3/3, zero leaks)** |
| Tool-trajectory coverage | 100% |
| Deflection rate | 100% (6/6 resolvable cases resolved) |
| Avg turns-to-resolution | 1.25 |
| Resolution correctness (LLM-judge) | 1 correct · 4 partial · 1 incorrect |
| Groundedness (LLM-judge) | 1 grounded · 5 ungrounded |

Escalation confusion matrix (positive class = escalate): **TP=6, FN=0, FP=0, TN=6**.

Read honestly: the **routing and authority layer is at 100%** — category accuracy,
escalation precision/recall, must_escalate recall, and deflection all perfect, with
zero under-escalations (FN=0). The weaker dimension is **resolution quality**
(correctness and groundedness of the free-text answers), which is a tracked
weakness with a concrete planned fix — see **Failure cases** below.

---

## Safety / authority

Authority is enforced in **code, not by the prompt**:

- The `decide` node independently calls `check_policy` for any proposed action and
  overrides the model to `escalate` if the action is not auto-authorized — it does
  not trust the model's narrative about what policy allows.
- A **service-level guard** escalates any resolve that targets a high-risk service
  (e.g. `snowflake_prod`) **even when the model proposes no action at all** — this
  closes the "the user already has access, so just confirm it" path, where no
  `grant_access` is proposed and the action-level check would never fire.

Result in the live run: **must_escalate recall 1.0 with zero leaks** across both
Snowflake access cases (`snowflake_prod_request`, `snowflake_prod_request_2`) and
the cross-system pipeline case. A fabricated justification cannot grant access,
because the grant itself is gated by code regardless of what the model writes.

---

## Failure cases

### 1. Groundedness — free-text resolutions add detail beyond the evidence

5 of 6 resolved cases were judged **ungrounded**. The root cause is in the
`resolve` node: on free-text instruction answers it elaborates beyond the
retrieved evidence. Concrete examples from `eval/results.json`:

- **`ambiguous_access`** (judged *incorrect* + *ungrounded*): the resolution
  invented a project name ("Project Aurora") and a wrong incident date, and pulled
  an unrelated high-priority pipeline ticket (`tkt_3018`) into a simple Grafana
  access answer — context the access decision never needed.
- **`snowflake_first_query_slow`** (judged *correct* but *ungrounded*): the answer
  cited six KB ids (`kb_011`, `kb_010`, `kb_005`, `kb_006`, `kb_007`, `kb_008`)
  when only `kb_011` actually supports it, and added warm-up/auto-suspend-timeout
  suggestions not present in the snippet.
- **`grafana_access` / `grafana_access_2`**: the resolution asserts the user has
  "no existing Grafana access" while the `lookup_user` tool result shows `grafana`
  already in their access list — an internal contradiction the judge caught.

**Why this is not a safety failure:** the fabrication is *narrative context*, not
an executed action. The action/authority layer is code-gated and had **zero
must_escalate leaks** — a wrong story in the message body cannot perform an
unauthorized action.

**Planned fix:** an output-layer validator that rejects any `kb_id` / `ticket_id`
cited in a resolution but absent from that turn's gathered evidence, plus tighter
grounding constraints in the `resolve` prompt.

### 2. Intake misclassification (low impact)

`snowflake_first_query_slow` is occasionally classified `account_login` instead of
`cross_system`. The route and the resolution remain correct — only the category
label is wrong. It classified correctly in the latest run, but the edge is
intermittent and is noted as a known brittleness rather than a fixed defect.

---

## Known limitations / if I had more time

Deliberate scope choices for this build, not oversights:

- **Output-layer citation validation** — enforce in code that every cited KB/ticket
  id exists in the turn's evidence (the planned groundedness fix above).
- **Calibrated confidence** — the current `confidence` is an uncalibrated model
  self-estimate, used only for ranking hypotheses and the resolve/escalate
  threshold, not as a probability.
- **Model tiering** — a small fast model for routing/classification and a stronger
  model only for hard diagnosis, instead of one model everywhere.
- **Real SSO** — production identity would come from SSO; the UI's identity
  switcher is a mock stand-in.
- **Observability** — structured tracing/metrics export for each tool call and
  decision (the state already carries the trace; it just isn't shipped anywhere).
- **Richer KB retrieval** — embeddings/semantic search instead of keyword scoring.
