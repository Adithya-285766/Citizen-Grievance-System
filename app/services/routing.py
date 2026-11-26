"""M4 department routing + least-loaded officer assignment (design doc 23.9, Algorithm 5)."""
from sqlalchemy import func

from ..extensions import db
from ..models import Complaint, ComplaintAssignment, User
from .workflow import set_status


def pick_officer(department_id):
    """Active officer of the department with the fewest Assigned/In Progress
    complaints; ties -> earliest last assignment.  None if no officer."""
    officers = User.query.filter_by(role="officer", department_id=department_id, is_active_flag=True).all()
    if not officers:
        return None

    def load(o):
        open_n = (db.session.query(func.count(ComplaintAssignment.assignment_id))
                  .join(Complaint, Complaint.complaint_id == ComplaintAssignment.complaint_id)
                  .filter(ComplaintAssignment.officer_id == o.user_id, ComplaintAssignment.is_current.is_(True),
                          Complaint.status.in_(("Assigned", "In Progress"))).scalar())
        last = (db.session.query(func.max(ComplaintAssignment.assigned_at))
                .filter(ComplaintAssignment.officer_id == o.user_id).scalar())
        return (open_n, last is not None, last or 0, o.user_id)

    return min(officers, key=load)


def close_current_assignment(complaint):
    for a in complaint.assignments:
        if a.is_current:
            a.is_current = False


def assign(complaint, category, actor=None, assignment_type="AUTO", remarks=None, department=None):
    """Create the current Complaint_Assignments row (no status change)."""
    dept = department or category.department
    officer = pick_officer(dept.department_id)
    close_current_assignment(complaint)
    a = ComplaintAssignment(complaint=complaint, department_id=dept.department_id,
                            officer_id=officer.user_id if officer else None,
                            assigned_by=actor.user_id if actor is not None else None,
                            assignment_type=assignment_type, is_current=True, remarks=remarks)
    db.session.add(a)
    return a


def route_complaint(complaint, category, actor=None, remark=None, assignment_type="AUTO"):
    """Algorithm 5 - set final category, assign department + officer, status Assigned."""
    complaint.final_category_id = category.category_id
    complaint.final_category = category
    a = assign(complaint, category, actor, assignment_type=assignment_type)
    db.session.flush()
    officer = db.session.get(User, a.officer_id) if a.officer_id else None
    officer_txt = officer.full_name if officer else "no officer available - department queue"
    msg = remark or f"Routed to {category.department.name} ({officer_txt})"
    set_status(complaint, "Assigned", actor, msg)
    return a
