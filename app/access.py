"""Record-level authorisation: citizens see only their own complaints, officers
only complaints currently assigned to their department, admins everything."""
from flask import abort

from .models import Complaint


def can_view(user, c):
    if user.role == "admin":
        return True
    if user.role == "citizen":
        return c.citizen_id == user.user_id
    if user.role == "officer":
        a = c.current_assignment
        return a is not None and a.department_id == user.department_id
    return False


def get_complaint_or_404(code, user):
    c = Complaint.query.filter_by(complaint_code=code).first()
    if c is None:
        abort(404)
    if not can_view(user, c):
        abort(404 if user.role == "citizen" else 403)  # citizens cannot even learn that a code exists
    return c
