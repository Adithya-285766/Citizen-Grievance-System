"""M5 officer dashboard: department queue, status updates, remarks, duplicates."""
from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import current_user
from sqlalchemy import case

from .access import can_view, get_complaint_or_404
from .auth import role_required
from .extensions import db
from .models import OPEN_STATUSES, Category, Complaint, ComplaintAssignment, DuplicateFlag, now
from .services.pipeline import override_priority, return_misrouted
from .services.workflow import TransitionError, add_remark, allowed_next, set_status

bp = Blueprint("officer", __name__)

PRIORITY_ORDER = case({"Critical": 0, "High": 1, "Medium": 2, "Low": 3}, value=Complaint.priority)


def filtered_queue(base_q):
    status = request.args.get("status", "open")
    priority = request.args.get("priority", "")
    category = request.args.get("category", "")
    search = request.args.get("q", "").strip()
    overdue = request.args.get("overdue", "")
    q = base_q
    if status == "open":
        q = q.filter(Complaint.status.in_(OPEN_STATUSES))
    elif status:
        q = q.filter(Complaint.status == status)
    if priority:
        q = q.filter(Complaint.priority == priority)
    if category:
        q = q.filter(Complaint.final_category.has(Category.name == category))
    if overdue:
        q = q.filter(Complaint.is_overdue.is_(True))
    if search:
        like = f"%{search}%"
        q = q.filter((Complaint.complaint_code.ilike(like)) | (Complaint.title.ilike(like)))
    q = q.order_by(PRIORITY_ORDER, Complaint.due_at.asc())
    return q, dict(status=status, priority=priority, category=category, q=search, overdue=overdue)


@bp.route("/officer/queue")
@role_required("officer")
def queue():
    base = (Complaint.query.join(ComplaintAssignment, (ComplaintAssignment.complaint_id == Complaint.complaint_id)
                                 & ComplaintAssignment.is_current.is_(True))
            .filter(ComplaintAssignment.department_id == current_user.department_id))
    q, f = filtered_queue(base)
    complaints = q.all()
    stats = {
        "assigned": base.filter(Complaint.status == "Assigned").count(),
        "in_progress": base.filter(Complaint.status == "In Progress").count(),
        "overdue": base.filter(Complaint.is_overdue.is_(True), Complaint.status.in_(OPEN_STATUSES)).count(),
        "resolved": base.filter(Complaint.status == "Resolved").count(),
        "mine": base.filter(ComplaintAssignment.officer_id == current_user.user_id,
                            Complaint.status.in_(OPEN_STATUSES)).count(),
    }
    cats = [c.name for c in current_user.department.categories] if current_user.department else []
    return render_template("officer/queue.html", complaints=complaints, f=f, stats=stats, cats=cats)


@bp.route("/officer/complaints/<code>")
@role_required("officer")
def detail(code):
    c = get_complaint_or_404(code, current_user)
    return render_template("staff/complaint_detail.html", c=c, actions=allowed_next(c.status, "officer"),
                           categories=Category.query.order_by(Category.category_id).all())


@bp.route("/officer/complaints/<code>/status", methods=["POST"])
@role_required("officer")
def update_status(code):
    c = get_complaint_or_404(code, current_user)
    action = request.form.get("action")
    remark = (request.form.get("remark") or "").strip()
    try:
        if action == "start":
            set_status(c, "In Progress", current_user, remark or "Work started")
        elif action == "resolve":
            set_status(c, "Resolved", current_user, remark)
        elif action == "reject":
            set_status(c, "Rejected", current_user, remark)
        elif action == "return":
            if c.status != "Assigned":
                raise TransitionError("Only assigned complaints can be returned for re-verification")
            if not remark:
                raise TransitionError("A reason is mandatory when returning a complaint")
            return_misrouted(c, current_user, remark)
        elif action == "remark":
            add_remark(c, current_user, remark)
        else:
            abort(400)
        db.session.commit()
        flash("Complaint updated.", "success")
    except TransitionError as e:
        db.session.rollback()
        flash(str(e), "danger")
    if action == "return" and not can_view(current_user, c):
        return redirect(url_for("officer.queue"))
    return redirect(url_for("officer.detail", code=code))


@bp.route("/officer/complaints/<code>/priority", methods=["POST"])
@role_required("officer")
def priority(code):
    c = get_complaint_or_404(code, current_user)
    try:
        override_priority(c, current_user, request.form.get("priority"), request.form.get("reason"))
        db.session.commit()
        flash("Priority updated and logged.", "success")
    except ValueError as e:
        db.session.rollback()
        flash(str(e), "danger")
    return redirect(url_for("officer.detail", code=code))


@bp.route("/officer/duplicates/<int:flag_id>", methods=["POST"])
@role_required("officer", "admin")
def duplicate_decision(flag_id):
    f = db.session.get(DuplicateFlag, flag_id) or abort(404)
    c = f.complaint
    if not can_view(current_user, c):
        abort(403)
    decision = request.form.get("decision")
    if f.flag_status != "PENDING":
        flash("This flag was already reviewed.", "warning")
    elif decision in ("confirm", "dismiss"):
        f.flag_status = "CONFIRMED" if decision == "confirm" else "DISMISSED"
        f.reviewed_by, f.reviewed_at = current_user.user_id, now()
        try:
            if decision == "confirm":
                c.parent_complaint_id = f.matched_complaint_id
                add_remark(c, current_user, f"Confirmed as duplicate of {f.matched.complaint_code}")
                if request.form.get("merge") and current_user.role == "officer" and c.status in ("Assigned", "In Progress"):
                    if c.status == "Assigned":
                        set_status(c, "In Progress", current_user, "Duplicate review")
                    set_status(c, "Resolved", current_user, f"merged with {f.matched.complaint_code}")
            db.session.commit()
            flash(f"Duplicate flag {f.flag_status.lower()}. No complaint was deleted.", "success")
        except TransitionError as e:
            db.session.rollback()
            flash(str(e), "danger")
    else:
        abort(400)
    target = "officer.detail" if current_user.role == "officer" else "admin.complaint_detail"
    nxt = request.form.get("next") or ""
    if not (nxt.startswith("/") and not nxt.startswith("//")):
        nxt = url_for(target, code=c.complaint_code)
    return redirect(nxt)
