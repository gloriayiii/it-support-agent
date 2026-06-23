---
kb_id: kb_011
applies_to: [snowflake_prod]
category: performance
title: Snowflake query slow or warehouse suspended
---

# Snowflake query slow or warehouse suspended

**Symptom:** the first query of the day is slow, or queries queue.

## Resolution
1. The analytics warehouse auto-suspends after idle; the first query resumes it (a few seconds) — re-run it.
2. For sustained slowness, check warehouse size and concurrency.
3. Look for a recent warehouse resize in the change log.
