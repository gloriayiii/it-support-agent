---
kb_id: kb_004
applies_to: [vpn]
category: networking
title: VPN will not connect
---

# VPN will not connect

**Symptom:** "gateway unreachable" or client hangs on connecting.

## Resolution
1. Confirm internet works without VPN.
2. Verify the user is signed into Okta (VPN depends on SSO).
3. Switch to the backup gateway in the client profile.
4. Clear the client cache / reinstall the profile.
5. Check the change log for recent VPN maintenance.
