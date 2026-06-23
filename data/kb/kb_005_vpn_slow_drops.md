---
kb_id: kb_005
applies_to: [vpn]
category: networking
title: VPN slow or disconnects
---

# VPN slow or disconnects

**Symptom:** throughput is low, or the session drops periodically.

## Resolution
1. Sessions are capped at **8 hours**; a drop near that mark is expected — reconnect.
2. On residential ISPs, prefer the nearest regional gateway.
3. Disable split-tunnel only if policy requires full tunnel.
4. If slowness started right after a firmware upgrade, expect transient settling; confirm against the change log.
