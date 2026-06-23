---
kb_id: kb_015
applies_to: [tableau]
category: bi-reporting
title: Tableau extract refresh failed or data is stale
---

# Tableau extract refresh failed or data is stale

**Symptom:** dashboards show outdated data; scheduled extract did not refresh.

## Resolution
1. Open the extract's refresh history; note the last success and the error.
2. Confirm the data source credentials are valid.
3. Re-run the extract manually.
4. If the extract depends on an **upstream pipeline** that has not produced fresh data, the extract cannot succeed until that pipeline does — investigate the upstream system and its recent changes.
