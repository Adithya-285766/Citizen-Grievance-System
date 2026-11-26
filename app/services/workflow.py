"""M4 workflow service - complaint lifecycle state machine (design doc 23.10, Table 16).

Submitted -> Under Verification -> Assigned -> In Progress -> Resolved / Rejected
Every accepted transition updates the complaint and appends one row to
Complaint_Status_History in the same transaction.  Any other request is refused.
"""
from ..extensions import db
from ..models import ComplaintStatusHistory, now

SYSTEM = "system"

# (from, to) -> roles allowed, remark mandatory?
TRANSITIONS = {
    (None, "Submitted"): ({"citizen"}, False),
    ("Submitted", "Under Verification"): ({SYSTEM}, False),
    ("Under Verification", "Assigned"): ({SYSTEM, "admin"}, False),
    ("Under Verification", "Rejected"): ({"admin"}, True),
    ("Assigned", "In Progress"): ({"officer"}, False),
    ("Assigned", "Under Verification"): ({"officer", "admin"}, True),   # returned as MISROUTED
    ("Assigned", "Rejected"): ({"officer", "admin"}, True),
    ("In Progress", "Rejected"): ({"officer", "admin"}, True),
    ("In Progress", "Resolved"): ({"officer"}, True),
}
FINAL = {"Resolved", "Rejected"}


class TransitionError(ValueError):
    pass


def allowed_next(status, role):
    return [to for (frm, to), (roles, _) in TRANSITIONS.items() if frm == status and role in roles]


def set_status(complaint, new_status, actor=None, remark=None):
    """actor: a User or None for the system."""
    role = actor.role if actor is not None else SYSTEM
    old = complaint.status if complaint.history else None
    key = (old, new_status)
    if key not in TRANSITIONS:
        raise TransitionError(f"Transition {old or '-'} -> {new_status} is not allowed")
    roles, remark_required = TRANSITIONS[key]
    if role not in roles:
        raise TransitionError(f"A {role} cannot move a complaint from {old} to {new_status}")
    remark = (remark or "").strip() or None
    if remark_required and not remark:
        raise TransitionError("A remark / reason is mandatory for this action")
    complaint.status = new_status
    complaint.updated_at = now()
    if new_status == "Resolved":
        complaint.resolved_at = now()
    h = ComplaintStatusHistory(complaint=complaint, old_status=old, new_status=new_status,
                               changed_by=actor.user_id if actor is not None else None, remark=remark)
    db.session.add(h)
    return h


def add_remark(complaint, actor, remark):
    """A remark without a status change (shown on the timeline as old == new)."""
    remark = (remark or "").strip()
    if not remark:
        raise TransitionError("Remark cannot be empty")
    if complaint.status in FINAL and actor.role != "admin":
        raise TransitionError("Closed complaints cannot be changed")
    h = ComplaintStatusHistory(complaint=complaint, old_status=complaint.status, new_status=complaint.status,
                               changed_by=actor.user_id, remark=remark)
    db.session.add(h)
    return h
