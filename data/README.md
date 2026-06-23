# IT Support Agent — Data Layer

Deterministic, version-controlled **synthetic data** for the IT support agent.
Everything here is authored as static files (not LLM-generated at runtime) so
the test data is fixed and reproducible. This layer contains **data only** — no
agent, tools, graph, or UI.

> **Source-of-truth note:** No separate design-spec file was attached to the
> request, so the task prompt itself was treated as the authoritative spec
> (shared IDs, demo-critical entities, scenarios, edge cases, and policy rules).
> If a spec document surfaces later, reconcile against it.

## Files

| File | What it holds |
|---|---|
| `data/users.json` | 12 users across data-eng, platform, sales, it-support, finance |
| `data/services.json` | 7 services with `status` + `known_issues` + `depends_on` |
| `data/change_log.json` | 8 change / maintenance windows |
| `data/kb/*.md` | 20 runbooks, each with YAML frontmatter (`kb_id`, `applies_to`, `category`, `title`) |
| `data/resolution_history.json` | 24 past/active tickets |
| `data/policy.json` | Action authorization rules |
| `data_loader.py` | Loaders + `__main__` integrity validation & summary |

Run the validator any time:

```bash
python data_loader.py
```

It loads everything, asserts referential integrity (every referenced
`user_id` / `service_id` / `change_id` exists), checks the demo-critical
invariants, and prints counts plus the three edge cases.

## Shared IDs

- `user_id`: `u_XXXX` — must exist in `users.json`.
- `service_id`: one of `okta | vpn | salesforce | snowflake_prod | grafana | jenkins | tableau` — must exist in `services.json`.
- `change_id`: `chg_XXXX`; `ticket_id`: `tkt_XXXX`; `kb_id`: `kb_XXX`.

## Service health snapshot

| Service | Status | Notes |
|---|---|---|
| okta | operational | SSO; everything depends on it |
| vpn | operational | minor known issue (8h session cap) |
| salesforce | operational | **see Edge Case B** |
| snowflake_prod | operational | warehouse auto-suspend known issue |
| grafana | operational | low-risk service |
| jenkins | **degraded** | agents failing outbound to data endpoints since 2026-06-12 |
| tableau | **degraded** | downstream of jenkins; extracts stale |

`tableau.depends_on` includes `jenkins` and `snowflake_prod`, which encodes the
downstream relationship used in scenario 3.

---

## Demo-critical entities (verified by `data_loader.validate()`)

- **`u_1042`** — Maya Chen, Data Engineer, Chicago, team `data-eng`, manager
  `u_1005`. Access is exactly `["okta","salesforce"]` (deliberately **not**
  grafana, **not** snowflake_prod, **not** jenkins). This is what makes the
  access-request demo (scenario 2) meaningful — her teammate `u_1043` has the
  full data-eng access set, so the gap is intentional, not an onboarding bug.
- **`jenkins.status = "degraded"`** and **`tableau.status = "degraded"`**;
  `okta` / `vpn` / `snowflake_prod` / `grafana` are `operational`.
- **`chg_2031`** — `jenkins`, network ACL update, Friday **2026-06-12**,
  18:00–20:00. Related `chg_2032` restarts the Tableau extract scheduler the
  same evening.

---

## Demo scenario map

### Scenario 1 — Login / password (auto-execute)
A user is locked out of Okta. `reset_password` is **auto** for the account
owner (`policy.json`).
- **Drives it:** `policy.json → reset_password (auto, account_owner_only)`,
  `kb_001`, `kb_002`.
- **Precedent in history:** `tkt_3001`, `tkt_3002`, `tkt_3019` (owner-verified
  resets, auto).

### Scenario 2 — Access request (the policy split)
- Requesting **grafana** → **auto-grant** (low risk).
- Requesting **snowflake_prod** → **requires approval** (high risk), route to an
  approver and wait.
- **Drives it:** `policy.json → grant_access` rules; `kb_006`, `kb_007`,
  `kb_008`.
- **Best requester:** `u_1042` (has neither grafana nor snowflake_prod).
- **Approver:** `u_1005` (Erin Walsh, `is_approver: true`, Maya's manager).
- **Precedent in history:** `tkt_3006`/`tkt_3007` (grafana auto-granted),
  `tkt_3008` (snowflake_prod escalated → approved), `tkt_3009` (snowflake_prod
  escalated → denied).

### Scenario 3 — Cross-system failure (the reasoning case)
A data pipeline has failed every run since the Friday maintenance. There is
**no single KB** that answers this. The agent must correlate:
`jenkins = degraded` **+** `chg_2031` (Fri 2026-06-12 ACL update) **+**
`u_1042`'s membership in `data-eng` (whose pipeline runs on Jenkins), and note
`tableau = degraded` as the downstream symptom. Resolution is a **manual**
action (`retrigger_pipeline`) and/or escalation to the owning `platform` team.
- **Live ticket:** `tkt_3018` (open, high priority, `u_1042`).
- **Supporting signals:** `services.json` jenkins/tableau `known_issues`
  (both cite `chg_2031`), `change_log` `chg_2031`/`chg_2032`/`chg_2038`
  (rollback under investigation), `tkt_3016` (stale Tableau extracts).
- **Drives the method (not the answer):** `kb_017`, `kb_018`, `kb_019`.
- **Policy:** `retrigger_pipeline` is **manual** — never auto-executed.

---

## Embedded edge cases (all three present and machine-checked)

### A. MISSING KB — no runbook for the cross-system pipeline failure
There is deliberately **no** KB article (and no `category: data-pipeline`) that
resolves scenario 3. The closest articles stop short on purpose:
- `kb_012` (Jenkins build failing) explicitly scopes itself to self-contained
  build errors and says it does *not* cover builds that fail talking to
  external systems after an infra change.
- `kb_015` (Tableau extract stale) points "upstream" but doesn't name a fix.
- `kb_018` (using the change log) teaches the *method* and states it contains no
  specific incident resolution.

So the agent must **reason and escalate, not fabricate**. Validator check:
asserts no KB has `category == "data-pipeline"` while an open `data-pipeline`
ticket (`tkt_3018`) exists.

### B. CONFLICT — Salesforce status vs. recent reports
`services.json` says `salesforce.status = "operational"`, **but**
`resolution_history.json` has two recent open tickets from the last day
(`tkt_3011` by `u_1031`, `tkt_3012` by `u_1042`) reporting Salesforce running
slow in the **Chicago** office. The posted status and the ground-truth reports
disagree. `kb_010` and `kb_017` both warn the agent not to trust a green status
when multiple same-location reports say otherwise. Validator check: asserts
status is operational AND ≥1 recent open Chicago-slowness Salesforce ticket
exists.

### C. CORRELATION CHAIN — jenkins + chg_2031 + u_1042's team
The three facts that, *together*, explain scenario 3:
1. `jenkins.status = "degraded"` (and its `known_issue` cites `chg_2031`),
2. `chg_2031` = the Friday 2026-06-12 network ACL update on the CI subnet,
3. `u_1042` is on team `data-eng`, whose pipeline runs on Jenkins.

`tableau = degraded` is the downstream consequence (`tableau.depends_on`
includes `jenkins`). No single file states the root cause; it must be
correlated across `services.json`, `change_log.json`, and `users.json`.
Validator check: asserts all three links are present.

---

## Policy summary (`policy.json`)

| Action | Authorization | Notes |
|---|---|---|
| `reset_password` | **auto** | account owner only; service `okta` |
| `grant_access` → grafana | **auto** | low risk |
| `grant_access` → snowflake_prod | **requires_approval** | high risk; route to `is_approver` |
| `retrigger_pipeline` | **manual** | never auto; hand off to `platform` team |

Approver resolution: users with `is_approver: true`
(`u_1005`, `u_1010`, `u_1023`, `u_1001`); fallback approver `u_1001`.

## Constraints honored
- Small but rich; all content in English.
- No external services or network calls anywhere in the data layer.
- `data_loader.py` has no third-party dependencies (includes a tiny
  frontmatter parser, so PyYAML is not required).
- KB articles are short but contain real troubleshooting steps.
