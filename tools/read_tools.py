"""
tools/read_tools.py
===================
The agent's five READ-ONLY tools, exposed as LangChain ``@tool`` callables.

These are the only tools the diagnose loop is allowed to call freely: they
inspect state but never change it. The docstrings below are what the LLM sees
when deciding which tool to call, so they are written to be precise about
*when* to use each tool and *what shape* it returns.

All data comes from the static ``data_loader`` layer; there are no network calls
and nothing is mutated.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

# Make the project root importable so `data_loader` resolves when this module is
# imported as `tools.read_tools`.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import data_loader  # noqa: E402

# --------------------------------------------------------------------------- #
# Load every source once at import; the data layer is static.
# --------------------------------------------------------------------------- #
_BUNDLE = data_loader.load_all()
_USERS: List[Dict[str, Any]] = _BUNDLE["users"]
_SERVICES: List[Dict[str, Any]] = _BUNDLE["services"]
_CHANGE_LOG: List[Dict[str, Any]] = _BUNDLE["change_log"]
_HISTORY: List[Dict[str, Any]] = _BUNDLE["resolution_history"]
_POLICY: Dict[str, Any] = _BUNDLE["policy"]
_KB: List[Dict[str, Any]] = _BUNDLE["kb"]

_USER_BY_ID = {u["user_id"]: u for u in _USERS}
_SERVICE_BY_ID = {s["service_id"]: s for s in _SERVICES}
_POLICY_BY_ACTION = {a["action"]: a for a in _POLICY["actions"]}


# --------------------------------------------------------------------------- #
# Tiny keyword search helpers (the spec is explicit: keyword match is fine for
# KB retrieval — don't over-engineer an embedding index here).
# --------------------------------------------------------------------------- #
def _tokenize(text: str) -> List[str]:
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if t]


def _keyword_score(query_tokens: List[str], *fields: str) -> int:
    """Count how many query tokens appear in the concatenated text fields."""
    haystack = set(_tokenize(" ".join(f for f in fields if f)))
    return sum(1 for t in set(query_tokens) if t in haystack)


# --------------------------------------------------------------------------- #
# 1. kb_search
# --------------------------------------------------------------------------- #
@tool
def kb_search(query: str, category: Optional[str] = None) -> List[Dict[str, Any]]:
    """Search the internal knowledge base / runbooks for articles relevant to a problem.

    Use this to find documented resolution steps before attempting a fix or
    deciding to escalate. If no article scores above zero, the KB has no guidance
    for this problem — say so and reason from other evidence rather than inventing
    steps.

    Args:
        query: Free-text description of the problem or symptom (e.g. "okta account
            locked", "vpn cannot connect", "pipeline failing").
        category: Optional KB category filter (e.g. "authentication", "access",
            "networking", "ci-cd", "bi-reporting", "performance"). Omit to search
            all categories.

    Returns:
        A list (best match first) of objects, each with: ``kb_id``, ``title``,
        ``snippet`` (first ~200 chars of the article body), and ``score`` (number
        of query keywords matched). Empty list if nothing matches.
    """
    query_tokens = _tokenize(query)
    results: List[Dict[str, Any]] = []
    for art in _KB:
        if category and art.get("category") != category:
            continue
        score = _keyword_score(
            query_tokens,
            art.get("title", ""),
            art.get("category", "") or "",
            " ".join(art.get("applies_to", [])),
            art.get("body", ""),
        )
        if score <= 0:
            continue
        body = art.get("body", "")
        results.append(
            {
                "kb_id": art.get("kb_id"),
                "title": art.get("title"),
                "snippet": body[:200] + ("…" if len(body) > 200 else ""),
                "score": score,
            }
        )
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:5]


# --------------------------------------------------------------------------- #
# 2. check_system_status
# --------------------------------------------------------------------------- #
@tool
def check_system_status(service_id: Optional[str] = None) -> Dict[str, Any]:
    """Check the live health of a service, its known issues, and recent changes.

    Use this to test whether a user's problem is explained by a service-wide
    outage/degradation or a recent change (e.g. a maintenance window), rather
    than something specific to the user.

    Args:
        service_id: The service to inspect — one of: ``okta``, ``vpn``,
            ``salesforce``, ``snowflake_prod``, ``grafana``, ``jenkins``,
            ``tableau``. Omit to get a one-line status of every service.

    Returns:
        If ``service_id`` is given: ``{service_id, display_name, status,
        known_issues[], recent_changes[]}`` where ``status`` is "operational" or
        "degraded", and ``recent_changes`` are change-log entries for that service
        (most recent first). If ``service_id`` is omitted: ``{"services": [...]}``
        with a ``{service_id, status}`` summary for each service.
    """
    if service_id is None:
        return {
            "services": [
                {"service_id": s["service_id"], "status": s["status"]}
                for s in _SERVICES
            ]
        }

    svc = _SERVICE_BY_ID.get(service_id)
    if svc is None:
        return {"error": f"unknown service_id '{service_id}'"}

    changes = sorted(
        (c for c in _CHANGE_LOG if c["service_id"] == service_id),
        key=lambda c: c.get("date", ""),
        reverse=True,
    )
    return {
        "service_id": svc["service_id"],
        "display_name": svc.get("display_name"),
        "status": svc.get("status"),
        "known_issues": svc.get("known_issues", []),
        "recent_changes": [
            {
                "change_id": c["change_id"],
                "title": c.get("title"),
                "type": c.get("type"),
                "date": c.get("date"),
                "day_of_week": c.get("day_of_week"),
                "status": c.get("status"),
                "description": c.get("description"),
            }
            for c in changes
        ],
    }


# --------------------------------------------------------------------------- #
# 3. lookup_user
# --------------------------------------------------------------------------- #
@tool
def lookup_user(user_id: str) -> Dict[str, Any]:
    """Look up a user's full profile: department, role, location, manager, and access.

    Use this to ground a request in who is asking — to check what services they
    already have, whether they own the account in question, and who their manager
    (a potential approver) is.

    Args:
        user_id: The user identifier, e.g. ``u_1042``.

    Returns:
        The full user record: ``{user_id, name, email, title, team, location,
        manager_id, is_approver, access[]}``. Returns ``{"error": ...}`` if the
        user does not exist.
    """
    user = _USER_BY_ID.get(user_id)
    if user is None:
        return {"error": f"unknown user_id '{user_id}'"}
    return dict(user)


# --------------------------------------------------------------------------- #
# 4. search_resolution_history
# --------------------------------------------------------------------------- #
@tool
def search_resolution_history(
    query: Optional[str] = None,
    category: Optional[str] = None,
    service_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Search past tickets for how similar problems were resolved (or escalated).

    Use this to find precedent: what was done for the same service/category before,
    whether it was auto-resolved or escalated, and whether other users are currently
    reporting the same thing (open tickets).

    Args:
        query: Optional free-text matched against ticket summaries/resolutions.
        category: Optional ticket category filter (e.g. "authentication", "access",
            "performance", "ci-cd", "data-pipeline", "bi-reporting", "networking").
        service_id: Optional service filter (e.g. ``snowflake_prod``).

    Returns:
        A list of matching tickets (open tickets first, then most recent), each
        with: ``ticket_id, user_id, service_id, category, status, priority,
        summary, resolution, action_taken, related_change``. Empty list if nothing
        matches.
    """
    query_tokens = _tokenize(query) if query else []
    matches: List[Dict[str, Any]] = []
    for t in _HISTORY:
        if category and t.get("category") != category:
            continue
        if service_id and t.get("service_id") != service_id:
            continue
        if query_tokens:
            score = _keyword_score(
                query_tokens, t.get("summary", "") or "", t.get("resolution", "") or ""
            )
            if score <= 0:
                continue
        matches.append(
            {
                "ticket_id": t["ticket_id"],
                "user_id": t["user_id"],
                "service_id": t["service_id"],
                "category": t["category"],
                "status": t["status"],
                "priority": t.get("priority"),
                "summary": t.get("summary"),
                "resolution": t.get("resolution"),
                "action_taken": t.get("action_taken"),
                "related_change": t.get("related_change"),
            }
        )

    # Open tickets first (live signal), then newest by opened_at.
    opened_at = {t["ticket_id"]: t.get("opened_at", "") for t in _HISTORY}
    matches.sort(
        key=lambda m: (m["status"] != "open", opened_at.get(m["ticket_id"], "")),
        reverse=False,
    )
    # The reverse=False above keeps open-first; flip the date for newest-first.
    matches.sort(key=lambda m: opened_at.get(m["ticket_id"], ""), reverse=True)
    matches.sort(key=lambda m: m["status"] != "open")  # stable: open first
    return matches


# --------------------------------------------------------------------------- #
# 5. check_policy
# --------------------------------------------------------------------------- #
@tool
def check_policy(
    action: str,
    service_id: Optional[str] = None,
    requester_user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Check whether an action is auto-allowed, needs approval, or must be handed off.

    This is the authorization oracle: consult it BEFORE proposing any write action
    (reset_password, grant_access, retrigger_pipeline). Authorization is decided by
    policy data, not by judgement — honor the returned ``auto_execute`` flag.

    Args:
        action: The action to evaluate — one of ``reset_password``, ``grant_access``,
            ``retrigger_pipeline``.
        service_id: The target service, where relevant (e.g. ``grafana`` vs
            ``snowflake_prod`` for grant_access — risk differs by service).
        requester_user_id: The user requesting the action, used to evaluate
            owner-only constraints (e.g. password resets must be for one's own
            account).

    Returns:
        ``{action, service_id, authorization, auto_execute, risk,
        approval_required?, requester_must_be_owner, allowed_for_requester,
        reason}`` where ``authorization`` is "auto" | "requires_approval" |
        "manual", ``auto_execute`` is true only when the agent may act without a
        human, and ``approval_required`` (present only when approval is needed)
        lists the approver role(s).
    """
    rule_action = _POLICY_BY_ACTION.get(action)
    if rule_action is None:
        return {"error": f"unknown action '{action}'"}

    authorization = rule_action.get("default_authorization", "manual")
    risk: Optional[str] = None
    reason = rule_action.get("description", "")
    approval_required: Optional[List[str]] = None

    # Per-service override (e.g. grant_access: grafana=auto vs snowflake_prod=approval).
    matched_rule = None
    for rule in rule_action.get("rules", []):
        if rule.get("match", {}).get("service_id") == service_id:
            matched_rule = rule
            break
    if matched_rule is not None:
        authorization = matched_rule.get("authorization", authorization)
        risk = matched_rule.get("risk_tier")
        reason = matched_rule.get("reason", reason)
        if matched_rule.get("approver_role"):
            approval_required = [matched_rule["approver_role"]]

    # Risk defaults when no per-service rule supplied one.
    if risk is None:
        risk = {
            "reset_password": "low",
            "retrigger_pipeline": "medium",
            "grant_access": "high",  # conservative when service unspecified
        }.get(action, "medium")

    if authorization == "requires_approval" and approval_required is None:
        approval_required = [
            _POLICY.get("approval_routing", {}).get("default_approver_role", "is_approver")
        ]

    constraints = rule_action.get("constraints", {})
    requester_must_be_owner = bool(constraints.get("requester_must_be_owner", False))

    auto_execute = authorization == "auto"

    # The requester may act automatically only if the action auto-executes AND any
    # owner-only constraint is satisfiable for this requester. We can confirm the
    # requester exists; true ownership of the *target* account is asserted by the
    # diagnose node (for password resets the requester is, by flow, the owner).
    allowed_for_requester = auto_execute
    if requester_must_be_owner and requester_user_id is None:
        allowed_for_requester = False
        reason = (reason + " Requester identity required to confirm account ownership.").strip()

    result: Dict[str, Any] = {
        "action": action,
        "service_id": service_id,
        "authorization": authorization,
        "auto_execute": auto_execute,
        "risk": risk,
        "requester_must_be_owner": requester_must_be_owner,
        "allowed_for_requester": allowed_for_requester,
        "reason": reason,
    }
    if approval_required is not None:
        result["approval_required"] = approval_required
    return result


# The read-only tool surface, ready to bind to the LLM.
READ_TOOLS = [
    kb_search,
    check_system_status,
    lookup_user,
    search_resolution_history,
    check_policy,
]
