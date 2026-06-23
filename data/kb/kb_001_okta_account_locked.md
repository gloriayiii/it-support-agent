---
kb_id: kb_001
applies_to: [okta]
category: authentication
title: Okta account locked after failed logins
---

# Okta account locked after failed logins

**Symptom:** "Your account is locked" or repeated login failures in Okta.

## Cause
Too many incorrect password/MFA attempts trips the lockout threshold (default 5 within 15 min).

## Resolution
1. Confirm the requester is the **account owner** (verify identity).
2. Clear the Okta lockout for the user.
3. If the password is unknown, trigger a self-service password reset (see kb_002).
4. Have the user wait 30s, then log in from a trusted device.

## Escalate if
- Lockout recurs immediately after clearing → possible credential-stuffing; notify IT security.
- Requester is **not** the account owner → do not reset on their behalf.
