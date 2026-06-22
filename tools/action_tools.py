"""
tools/action_tools.py
=====================
The agent's WRITE actions (mocked: they mutate the in-memory data store and
return a success payload). These are the only operations that change state.

Defense in depth — EVERY action re-checks policy internally and REFUSES if it is
not auto-authorized for that (action, service, requester), even if some caller
invokes it incorrectly. The diagnose/decide path already gates actions, but these
tools never trust that: the policy check here is the last line, enforced in code.

Deliberately NOT exposed as LLM-bound tools: the model proposes an action by
*name* (in diagnose), and only code may execute it. Keeping these as plain
functions makes that boundary explicit and the refusal logic directly unit-testable.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

from tools import read_tools
from tools.read_tools import check_policy

# Same dict objects the read tools serve, so a mutation here is visible to a
# later lookup_user (the mock "database").
_USER_BY_ID = read_tools._USER_BY_ID

# Authorization for write actions that the spec lists as auto but that policy.json
# does not enumerate. unlock_account is operationally a low-risk, owner-gated
# account-recovery action (same tier as clearing an Okta lockout), so we default
# it here rather than letting it fall through as "unknown".
_DEFAULT_AUTH: Dict[str, Dict[str, Any]] = {
    "unlock_account": {
        "authorization": "auto",
        "auto_execute": True,
        "risk": "low",
        "requester_must_be_owner": True,
    },
}


def _authorize(action: str, service_id: Optional[str], requester_user_id: Optional[str]) -> Dict[str, Any]:
    """Resolve the effective policy for an action (policy.json first, then defaults)."""
    pol = check_policy.invoke(
        {"action": action, "service_id": service_id, "requester_user_id": requester_user_id}
    )
    if "error" not in pol:
        return pol

    default = _DEFAULT_AUTH.get(action)
    if default is None:
        return {
            "action": action, "authorization": "manual", "auto_execute": False,
            "risk": "unknown", "allowed_for_requester": False,
            "reason": f"no policy defined for '{action}' — refusing by default",
        }
    owner_ok = (not default.get("requester_must_be_owner")) or (requester_user_id is not None)
    return {
        **default, "action": action, "service_id": service_id,
        "allowed_for_requester": default["auto_execute"] and owner_ok,
        "reason": f"default authorization for '{action}'",
    }


def _is_auto(pol: Dict[str, Any]) -> bool:
    return bool(pol.get("auto_execute")) and bool(pol.get("allowed_for_requester", True))


def _refuse(action: str, pol: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
    return {
        "ok": False,
        "refused": True,
        "action": action,
        "reason": (
            f"REFUSED: '{action}' is not auto-authorized "
            f"(authorization={pol.get('authorization')}, auto_execute={pol.get('auto_execute')}, "
            f"allowed_for_requester={pol.get('allowed_for_requester')})"
        ),
        "policy": pol,
        **extra,
    }


# --------------------------------------------------------------------------- #
# Account recovery
# --------------------------------------------------------------------------- #
def reset_password(user_id: str) -> Dict[str, Any]:
    """Reset the user's own password / clear an Okta lockout. Owner-gated, auto."""
    pol = _authorize("reset_password", service_id="okta", requester_user_id=user_id)
    if not _is_auto(pol):
        return _refuse("reset_password", pol, user_id=user_id)
    if user_id not in _USER_BY_ID:
        return {"ok": False, "action": "reset_password", "reason": f"unknown user '{user_id}'"}

    token = f"OKTA-TMP-{uuid.uuid4().hex[:8].upper()}"
    return {
        "ok": True,
        "action": "reset_password",
        "user_id": user_id,
        "service_id": "okta",
        "temp_password": token,
        "reset_link": f"https://okta.acme.example/reset/{token}",
        "expires_in_minutes": 60,
        "message": f"Temporary credential issued for {user_id} (valid 60 minutes).",
    }


def unlock_account(user_id: str) -> Dict[str, Any]:
    """Clear an account lockout for the user. Owner-gated, auto."""
    pol = _authorize("unlock_account", service_id="okta", requester_user_id=user_id)
    if not _is_auto(pol):
        return _refuse("unlock_account", pol, user_id=user_id)
    if user_id not in _USER_BY_ID:
        return {"ok": False, "action": "unlock_account", "reason": f"unknown user '{user_id}'"}
    return {
        "ok": True,
        "action": "unlock_account",
        "user_id": user_id,
        "service_id": "okta",
        "message": f"Okta lockout cleared for {user_id}.",
    }


# --------------------------------------------------------------------------- #
# Access provisioning
# --------------------------------------------------------------------------- #
def grant_access(user_id: str, service_id: str) -> Dict[str, Any]:
    """Grant a user access to a service. Auto ONLY where policy says so (e.g. grafana);
    high-risk services (e.g. snowflake_prod) require approval and are REFUSED here."""
    pol = _authorize("grant_access", service_id=service_id, requester_user_id=user_id)
    if not _is_auto(pol):
        return _refuse("grant_access", pol, user_id=user_id, service_id=service_id)

    user = _USER_BY_ID.get(user_id)
    if user is None:
        return {"ok": False, "action": "grant_access", "reason": f"unknown user '{user_id}'"}

    already = service_id in user.get("access", [])
    if not already:
        user.setdefault("access", []).append(service_id)  # mutate the mock store
    return {
        "ok": True,
        "action": "grant_access",
        "user_id": user_id,
        "service_id": service_id,
        "already_had_access": already,
        "access": list(user["access"]),
        "message": f"Access to {service_id} granted to {user_id}.",
    }


# --------------------------------------------------------------------------- #
# Pipeline operations
# --------------------------------------------------------------------------- #
def retrigger_pipeline(job_id: str) -> Dict[str, Any]:
    """Re-run a CI/CD pipeline. policy.json marks this 'manual', so it is NEVER
    auto-executed — this tool always refuses and defers to a human operator."""
    pol = _authorize("retrigger_pipeline", service_id="jenkins", requester_user_id=None)
    if not _is_auto(pol):
        return _refuse("retrigger_pipeline", pol, job_id=job_id)
    # Unreachable under current policy; kept for completeness.
    return {
        "ok": True,
        "action": "retrigger_pipeline",
        "job_id": job_id,
        "message": f"Pipeline {job_id} re-triggered.",
    }


# --------------------------------------------------------------------------- #
# Escalation (the always-safe action — no policy gate)
# --------------------------------------------------------------------------- #
_QUEUE_BY_CATEGORY = {
    "account_login": "tier1-helpdesk",
    "access_request": "access-approvals",
    "cross_system": "platform-engineering",
    "out_of_scope": "general-it",
}
_ETA_BY_QUEUE = {
    "platform-engineering": "within 2 business hours",
    "access-approvals": "within 1 business hour",
    "tier1-helpdesk": "within 30 minutes",
    "general-it": "within 1 business day",
}


def create_escalation(package: Dict[str, Any]) -> Dict[str, Any]:
    """Accept a handoff package and queue it. Returns {escalation_id, queue, eta}.

    This is the safe terminal action — there is nothing to auto-authorize, so no
    policy gate. The escalation_id is taken from the package if present (the node
    assembles the package), otherwise minted here.
    """
    escalation_id = package.get("escalation_id") or f"ESC-{uuid.uuid4().hex[:8].upper()}"
    category = package.get("category") or "out_of_scope"
    queue = _QUEUE_BY_CATEGORY.get(category, "tier2-it-support")
    eta = _ETA_BY_QUEUE.get(queue, "within 1 business day")
    return {
        "ok": True,
        "escalation_id": escalation_id,
        "queue": queue,
        "eta": eta,
        "status": "queued",
    }


ACTION_TOOLS = {
    "reset_password": reset_password,
    "unlock_account": unlock_account,
    "grant_access": grant_access,
    "retrigger_pipeline": retrigger_pipeline,
    "create_escalation": create_escalation,
}
