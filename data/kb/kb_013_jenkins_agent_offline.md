---
kb_id: kb_013
applies_to: [jenkins]
category: ci-cd
title: Jenkins agent offline / builds stuck in queue
---

# Jenkins agent offline / builds stuck in queue

**Symptom:** builds sit in the queue; an agent shows offline.

## Resolution
1. In Manage Nodes, check the agent status and log.
2. Reconnect the agent / restart the JNLP service on the host.
3. Verify label expressions match an online agent.
4. Restarting a pipeline run is a **manual** action handed to the platform team — the agent must not auto-retrigger pipelines.
