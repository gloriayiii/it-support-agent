"""Tool inventory for the IT support agent.

Only READ-ONLY tools are exposed here. Action (write) tools — reset_password,
grant_access, retrigger_pipeline, create_escalation — are deliberately not yet
implemented; they belong to the resolve/escalate nodes and carry policy gates.
"""

from .read_tools import READ_TOOLS

__all__ = ["READ_TOOLS"]
