---
kb_id: kb_012
applies_to: [jenkins]
category: ci-cd
title: Jenkins build failing (common causes)
---

# Jenkins build failing (common causes)

Covers the everyday build failures. (For agent/connectivity problems see kb_013.)

## Triage
1. Open the failing build's console log; read the first error, not the last.
2. **Compile/test failures** → code issue; return to the author.
3. **"No space left on device"** → clear workspace and Docker cache on the agent.
4. **Dependency download fails** → check the artifact repository.
5. Re-run once to rule out flakiness.

> This runbook covers self-contained build errors. It does **not** cover cases where builds start fine but fail talking to *external* systems after an infrastructure change — investigate the environment for that.
