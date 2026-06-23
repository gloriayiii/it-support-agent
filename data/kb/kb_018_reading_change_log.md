---
kb_id: kb_018
applies_to: [general]
category: general
title: Using the change log to assess impact
---

# Using the change log to assess impact

When a problem starts abruptly, a recent change is a prime suspect.

## Method
1. Note when the symptom began.
2. Find change-log entries for that service (and its dependencies) around that time.
3. A change to one service can affect **downstream** services that depend on it — check `depends_on`.
4. Correlation is not proof: confirm with logs before assuming a change is the cause.

> This runbook explains the *general* method. It does not contain a resolution for any specific incident — you must do the correlation for the case at hand.
