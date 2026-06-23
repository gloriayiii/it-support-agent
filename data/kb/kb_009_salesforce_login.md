---
kb_id: kb_009
applies_to: [salesforce]
category: authentication
title: Salesforce login / SSO errors
---

# Salesforce login / SSO errors

**Symptom:** SSO redirect error or "insufficient privileges" at login.

## Resolution
1. Confirm the user can log into Okta (Salesforce uses Okta SSO).
2. Clear the existing Okta session and re-authenticate.
3. Verify the user's Salesforce profile is active.
4. If it is a permissions error, check profile/permission sets.
