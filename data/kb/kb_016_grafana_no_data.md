---
kb_id: kb_016
applies_to: [grafana]
category: monitoring
title: Grafana panel shows "No data"
---

# Grafana panel shows "No data"

**Symptom:** a panel renders but displays no data.

## Resolution
1. Check the panel's time range.
2. Verify the datasource is healthy (Datasources → Test).
3. After an upgrade, datasource UIDs can change — repoint the panel.
4. Confirm the underlying metric is still being emitted.
