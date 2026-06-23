---
kb_id: kb_003
applies_to: [okta]
category: authentication
title: Okta MFA device lost or re-enrollment
---

# Okta MFA device lost or re-enrollment

**Symptom:** user has a new phone/security key, or is stuck in an MFA prompt loop.

## Resolution
1. Verify identity through a second channel (manager confirmation or recovery question).
2. Reset the user's MFA factors in Okta.
3. Have the user re-enroll push and/or WebAuthn.
4. Note: the 2026 MFA policy update may force WebAuthn re-enrollment.
