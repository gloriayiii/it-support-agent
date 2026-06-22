"""
data_loader.py
==============
Loader module for the IT support agent's DATA LAYER (data only — no agent,
tools, graph, or UI here).

All sources are static, version-controlled files under ./data. Nothing is
generated at runtime, there are no network calls, and no external packages are
required (a tiny YAML-frontmatter parser is included so PyYAML is not needed).

Run directly to load everything, assert referential integrity, and print a
summary plus the three embedded edge cases:

    python data_loader.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

# Resolve paths relative to THIS file so the loader works from any CWD.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
KB_DIR = DATA_DIR / "kb"

# The canonical, fixed service universe (per the design spec / shared-ID system).
VALID_SERVICE_IDS = {
    "okta",
    "vpn",
    "salesforce",
    "snowflake_prod",
    "grafana",
    "jenkins",
    "tableau",
}


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _parse_frontmatter(text: str) -> Dict[str, Any]:
    """Minimal YAML-frontmatter parser for the simple key/value + inline-list
    format used by the KB files. Returns {} if no frontmatter block is found."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: Dict[str, Any] = {}
    body_start = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            body_start = i + 1
            break
        line = lines[i]
        if ":" not in line:
            continue
        key, _, raw = line.partition(":")
        key = key.strip()
        raw = raw.strip()
        if raw.startswith("[") and raw.endswith("]"):
            inner = raw[1:-1].strip()
            value: Any = (
                [item.strip() for item in inner.split(",") if item.strip()]
                if inner
                else []
            )
        else:
            value = raw.strip().strip('"').strip("'")
        meta[key] = value
    meta["_body_start_line"] = body_start
    return meta


# --------------------------------------------------------------------------- #
# Per-source loaders
# --------------------------------------------------------------------------- #
def load_users() -> List[Dict[str, Any]]:
    return _read_json(DATA_DIR / "users.json")["users"]


def load_services() -> List[Dict[str, Any]]:
    return _read_json(DATA_DIR / "services.json")["services"]


def load_change_log() -> List[Dict[str, Any]]:
    return _read_json(DATA_DIR / "change_log.json")["change_log"]


def load_resolution_history() -> List[Dict[str, Any]]:
    return _read_json(DATA_DIR / "resolution_history.json")["resolution_history"]


def load_policy() -> Dict[str, Any]:
    return _read_json(DATA_DIR / "policy.json")


def load_kb() -> List[Dict[str, Any]]:
    """Load every runbook, parsing frontmatter (kb_id, applies_to, category, title)
    and keeping the markdown body."""
    articles: List[Dict[str, Any]] = []
    for path in sorted(KB_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        meta = _parse_frontmatter(text)
        body_start = meta.pop("_body_start_line", None)
        body = "\n".join(text.splitlines()[body_start:]) if body_start else text
        articles.append(
            {
                "kb_id": meta.get("kb_id"),
                "applies_to": meta.get("applies_to", []),
                "category": meta.get("category"),
                "title": meta.get("title"),
                "path": str(path.relative_to(BASE_DIR)),
                "body": body.strip(),
            }
        )
    return articles


def load_all() -> Dict[str, Any]:
    """Convenience bundle of every source loaded into memory."""
    return {
        "users": load_users(),
        "services": load_services(),
        "change_log": load_change_log(),
        "resolution_history": load_resolution_history(),
        "policy": load_policy(),
        "kb": load_kb(),
    }


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate(bundle: Dict[str, Any]) -> List[str]:
    """Assert referential integrity and the demo-critical invariants.
    Returns a human-readable list describing the 3 embedded edge cases.
    Raises AssertionError on any integrity violation."""
    users = bundle["users"]
    services = bundle["services"]
    change_log = bundle["change_log"]
    history = bundle["resolution_history"]
    policy = bundle["policy"]
    kb = bundle["kb"]

    user_ids = {u["user_id"] for u in users}
    service_ids = {s["service_id"] for s in services}
    by_service = {s["service_id"]: s for s in services}
    by_user = {u["user_id"]: u for u in users}

    # --- service universe matches the shared-ID system -------------------- #
    assert service_ids == VALID_SERVICE_IDS, (
        f"services.json must define exactly {sorted(VALID_SERVICE_IDS)}; "
        f"got {sorted(service_ids)}"
    )

    # --- every referenced service_id exists ------------------------------- #
    for c in change_log:
        assert c["service_id"] in service_ids, f"{c['change_id']} -> bad service_id"
        for rel in c.get("related_changes", []):
            assert any(x["change_id"] == rel for x in change_log), (
                f"{c['change_id']} references missing change {rel}"
            )
    for t in history:
        assert t["service_id"] in service_ids, f"{t['ticket_id']} -> bad service_id"
        if t.get("related_change"):
            assert any(x["change_id"] == t["related_change"] for x in change_log), (
                f"{t['ticket_id']} references missing change {t['related_change']}"
            )
    for s in services:
        for dep in s.get("depends_on", []):
            assert dep in service_ids, f"{s['service_id']} depends on missing {dep}"
    for rule_action in policy["actions"]:
        for rule in rule_action.get("rules", []):
            sid = rule.get("match", {}).get("service_id")
            if sid is not None:
                assert sid in service_ids, f"policy references missing service {sid}"
        for sid in rule_action.get("constraints", {}).get("applies_to_services", []):
            assert sid in service_ids, f"policy constraint references missing {sid}"
    for art in kb:
        for sid in art["applies_to"]:
            assert sid == "general" or sid in service_ids, (
                f"{art['kb_id']} applies_to unknown service {sid}"
            )

    # --- every referenced user_id exists ---------------------------------- #
    for c in change_log:
        assert c["requested_by"] in user_ids, f"{c['change_id']} -> bad requested_by"
    for t in history:
        assert t["user_id"] in user_ids, f"{t['ticket_id']} -> bad user_id"
    for u in users:
        if u.get("manager_id") is not None:
            assert u["manager_id"] in user_ids, f"{u['user_id']} -> bad manager_id"
        for sid in u.get("access", []):
            assert sid in service_ids, f"{u['user_id']} access -> bad service {sid}"

    # --- demo-critical entities ------------------------------------------- #
    u1042 = by_user.get("u_1042")
    assert u1042, "demo-critical user u_1042 missing"
    assert u1042["title"] == "Data Engineer"
    assert u1042["location"] == "Chicago"
    assert u1042["team"] == "data-eng"
    assert u1042["access"] == ["okta", "salesforce"], (
        "u_1042 access must be exactly ['okta','salesforce']"
    )

    assert by_service["jenkins"]["status"] == "degraded"
    assert by_service["tableau"]["status"] == "degraded"
    for sid in ("okta", "vpn", "snowflake_prod", "grafana"):
        assert by_service[sid]["status"] == "operational", f"{sid} must be operational"

    chg2031 = next((c for c in change_log if c["change_id"] == "chg_2031"), None)
    assert chg2031, "demo-critical change chg_2031 missing"
    assert chg2031["service_id"] == "jenkins"
    assert chg2031["date"] == "2026-06-12"
    assert chg2031["day_of_week"] == "Friday"

    # --- policy rules match the spec -------------------------------------- #
    actions = {a["action"]: a for a in policy["actions"]}
    assert actions["reset_password"]["default_authorization"] == "auto"
    assert actions["retrigger_pipeline"]["default_authorization"] == "manual"
    grant_rules = {
        r["match"]["service_id"]: r["authorization"]
        for r in actions["grant_access"]["rules"]
    }
    assert grant_rules["grafana"] == "auto"
    assert grant_rules["snowflake_prod"] == "requires_approval"

    # --- detect & assert the three embedded edge cases -------------------- #
    edge_cases: List[str] = []

    # A. MISSING KB for the cross-system pipeline failure.
    kb_categories = {a["category"] for a in kb}
    pipeline_ticket = next(
        (t for t in history
         if t["category"] == "data-pipeline" and t["status"] == "open"),
        None,
    )
    assert "data-pipeline" not in kb_categories, (
        "Edge case A broken: a KB now directly covers the pipeline failure."
    )
    assert pipeline_ticket is not None, (
        "Edge case A broken: no open data-pipeline ticket to drive scenario 3."
    )
    edge_cases.append(
        "A. MISSING KB  — open data-pipeline ticket "
        f"{pipeline_ticket['ticket_id']} (user {pipeline_ticket['user_id']}) has NO "
        "matching runbook (no KB has category 'data-pipeline'). Agent must "
        "reason + escalate, not fabricate. (Supports scenario 3.)"
    )

    # B. CONFLICT: salesforce operational vs. recent 'slow in Chicago' reports.
    assert by_service["salesforce"]["status"] == "operational"
    sf_conflicts = [
        t for t in history
        if t["service_id"] == "salesforce"
        and t["category"] == "performance"
        and t["status"] == "open"
        and t["opened_at"].startswith("2026-06-15")
        and "Chicago" in t["summary"]
    ]
    assert sf_conflicts, "Edge case B broken: no recent Salesforce-slow-Chicago ticket."
    edge_cases.append(
        "B. CONFLICT    — services.json says salesforce='operational', but "
        f"{len(sf_conflicts)} recent open ticket(s) "
        f"({', '.join(t['ticket_id'] for t in sf_conflicts)}) report Salesforce "
        "slow in the Chicago office. Status vs. reports disagree."
    )

    # C. CORRELATION CHAIN: jenkins degraded + chg_2031 + u_1042's team.
    teammates = [u for u in users if u["team"] == "data-eng"]
    assert by_service["jenkins"]["status"] == "degraded"
    assert chg2031["service_id"] == "jenkins"
    assert u1042["team"] == "data-eng" and teammates, "Edge case C team link missing"
    edge_cases.append(
        "C. CORRELATION — jenkins=degraded  +  chg_2031 (jenkins ACL update, "
        "Fri 2026-06-12)  +  u_1042 on team 'data-eng' (whose pipeline runs on "
        "Jenkins) together explain scenario 3. tableau=degraded is the downstream "
        "effect. No single source states this; it must be correlated."
    )

    return edge_cases


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    bundle = load_all()
    edge_cases = validate(bundle)

    print("=" * 68)
    print("IT SUPPORT AGENT — DATA LAYER")
    print("=" * 68)
    print("Referential integrity: OK (all referenced IDs exist)\n")

    print("Counts per source")
    print("-" * 68)
    print(f"  users ................. {len(bundle['users'])}")
    print(f"  services .............. {len(bundle['services'])}")
    print(f"  change_log ............ {len(bundle['change_log'])}")
    print(f"  resolution_history .... {len(bundle['resolution_history'])}")
    print(f"  kb runbooks ........... {len(bundle['kb'])}")
    print(f"  policy actions ........ {len(bundle['policy']['actions'])}")

    degraded = [s["service_id"] for s in bundle["services"] if s["status"] == "degraded"]
    open_tickets = [t["ticket_id"] for t in bundle["resolution_history"] if t["status"] == "open"]
    print(f"\n  degraded services ..... {', '.join(degraded)}")
    print(f"  open tickets .......... {', '.join(open_tickets)}")

    print("\nEmbedded edge cases")
    print("-" * 68)
    for ec in edge_cases:
        print(f"  {ec}\n")

    print("All assertions passed.")
