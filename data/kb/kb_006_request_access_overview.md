---
kb_id: kb_006
applies_to: [okta]
category: access
title: How service access requests are handled
---

# How service access requests are handled

Access is granted based on the **risk tier** of the target service.

| Service | Risk | Handling |
|---|---|---|
| grafana | low | auto-grant |
| snowflake_prod | high | requires approval |

## Process
1. Identify the requested service.
2. Look up its authorization rule in `policy.json`.
3. Low-risk → grant. High-risk → route to an approver and wait.
4. Never grant high-risk access without recorded approval.
