---
kb_id: kb_017
applies_to: [general]
category: general
title: Where to check service status and maintenance windows
---

# Where to check service status and maintenance windows

## How to check
1. **Current health:** `services.json` — each service has a `status` and `known_issues`.
2. **Recent/planned changes:** `change_log.json` — maintenance and change windows with dates.
3. Cross-reference the symptom's start time against recent windows.

> Status is a point-in-time signal. If user reports contradict the posted status, trust the pattern of reports and dig deeper rather than closing the issue.
