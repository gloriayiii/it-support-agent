---
kb_id: kb_010
applies_to: [salesforce]
category: performance
title: Salesforce running slow (general)
---

# Salesforce running slow (general)

**Symptom:** list views, reports, or page loads are sluggish.

## Triage
1. Determine scope: one user, one office, or everyone?
2. Check `services.json` status and any active Salesforce change.
3. Have the user test on a different network (e.g. mobile/LTE) to isolate local vs. platform.
4. Clear browser cache; disable heavy browser extensions.
5. For report slowness, reduce row counts / add filters.

> If the platform status shows operational but multiple users in **one location** report slowness, treat it as a possible localized network issue and gather more reports before concluding — do not assume the platform is fine just because the dashboard says so.
