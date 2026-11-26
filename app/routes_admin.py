"""M5 admin: analytics dashboard, manual review queue, complaints, departments,
officers, escalations, duplicates and model-evaluation pages."""
import json

from flask import (Blueprint, abort, current_app, flash, redirect, render_template, request, send_from_directory,
                   url_for)
from flask_login import current_user
from sqlalchemy import case

from .access import get_complaint_or_404
from .auth import role_required
from .extensions import db
from .forms import DepartmentForm, OfficerForm
from .models import (OPEN_STATUSES, Category, Complaint, ComplaintAssignment, Department, DuplicateFlag,
                     EscalationLog, User, now)
from .routes_officer import filtered_queue
from .services.analytics import totals
from .services.pipeline import override_priority, verify_complaint
from .services.routing import assign
from .services.sla import run_sla_check
from .services.workflow import TransitionError, add_remark, set_status

bp = Blueprint("admin", __name__, url_prefix="/admin")
PRIORITY_ORDER = case({"Critical": 0, "High": 1, "Medium": 2, "Low": 3}, value=Complaint.priority)


def _run_sla():
    try:
        run_sla_check(current_app.config["SLA_HOURS"], current_app.config["SLA_TIME_SCALE"])
    except Exception:
        db.session.rollback()


@bp.route("/dashboard")
@role_required("admin")
def dashboard():
    _run_sla()  # the monitor also runs whenever the dashboard is opened (23.11)
    overdue = (Complaint.query.filter(Complaint.is_overdue.is_(True), Complaint.status.in_(OPEN_STATUSES))
               .order_by(Complaint.escalation_level.desc(), Complaint.due_at).limit(8).all())
    review = (Complaint.query.filter_by(status="Under Verification")
              .order_by(PRIORITY_ORDER, Complaint.created_at).limit(6).all())
    escalations = EscalationLog.query.order_by(EscalationLog.escalated_at.desc()).limit(6).all()
    return render_template("admin/dashboard.html", t=totals(), overdue=overdue, review=review,
                           escalations=escalations, scale=current_app.config["SLA_TIME_SCALE"])


@bp.route("/review")
@role_required("admin")
def review_queue():
    items = (Complaint.query.filter_by(status="Under Verification")
             .order_by(PRIORITY_ORDER, Complaint.created_at).all())
    return render_template("admin/review_list.html", items=items)


@bp.route("/review/<code>", methods=["GET", "POST"])
@role_required("admin")
def review(code):
    c = get_complaint_or_404(code, current_user)
    cats = Category.query.order_by(Category.category_id).all()
    if request.method == "POST":
        action = request.form.get("action")
        try:
            if action not in ("confirm", "correct", "reject"):
                abort(400)
            verify_complaint(c, current_user, action, request.form.get("category") if action == "correct" else None,
                             request.form.get("remark"))
            db.session.commit()
            flash(f"{c.complaint_code}: " + ("rejected." if action == "reject" else
                                             f"verified and routed to {c.department.name}."), "success")
            return redirect(url_for("admin.review_queue"))
        except (TransitionError, ValueError) as e:
            db.session.rollback()
            flash(str(e), "danger")
    return render_template("admin/review.html", c=c, categories=cats)


@bp.route("/complaints")
@role_required("admin")
def complaints():
    q, f = filtered_queue(Complaint.query)
    dept = request.args.get("dept", "")
    if dept:
        q = q.join(ComplaintAssignment, (ComplaintAssignment.complaint_id == Complaint.complaint_id)
                   & ComplaintAssignment.is_current.is_(True)).filter(ComplaintAssignment.department_id == int(dept))
    f["dept"] = dept
    return render_template("admin/complaints.html", complaints=q.all(), f=f,
                           cats=[c.name for c in Category.query.order_by(Category.category_id)],
                           depts=Department.query.order_by(Department.name).all())


@bp.route("/complaints/<code>")
@role_required("admin")
def complaint_detail(code):
    c = get_complaint_or_404(code, current_user)
    return render_template("staff/complaint_detail.html", c=c, actions=[],
                           categories=Category.query.order_by(Category.category_id).all(),
                           depts=Department.query.filter_by(is_active=True).order_by(Department.name).all())


@bp.route("/complaints/<code>/reassign", methods=["POST"])
@role_required("admin")
def reassign(code):
    c = get_complaint_or_404(code, current_user)
    dept = db.session.get(Department, request.form.get("department_id", type=int)) or abort(400)
    if c.status not in ("Assigned", "In Progress"):
        flash("Only assigned or in-progress complaints can be reassigned.", "warning")
    else:
        a = assign(c, c.final_category, current_user, "REASSIGN", request.form.get("remark"), department=dept)
        db.session.flush()
        add_remark(c, current_user, f"Reassigned to {dept.name}" + (f" ({a.officer.full_name})" if a.officer else ""))
        db.session.commit()
        flash(f"Reassigned to {dept.name}.", "success")
    return redirect(url_for("admin.complaint_detail", code=code))


@bp.route("/complaints/<code>/priority", methods=["POST"])
@role_required("admin")
def priority(code):
    c = get_complaint_or_404(code, current_user)
    try:
        override_priority(c, current_user, request.form.get("priority"), request.form.get("reason"))
        db.session.commit()
        flash("Priority updated and logged.", "success")
    except ValueError as e:
        db.session.rollback()
        flash(str(e), "danger")
    return redirect(url_for("admin.complaint_detail", code=code))


@bp.route("/complaints/<code>/reject", methods=["POST"])
@role_required("admin")
def reject(code):
    c = get_complaint_or_404(code, current_user)
    try:
        set_status(c, "Rejected", current_user, request.form.get("remark"))
        db.session.commit()
        flash("Complaint rejected.", "success")
    except TransitionError as e:
        db.session.rollback()
        flash(str(e), "danger")
    return redirect(url_for("admin.complaint_detail", code=code))


@bp.route("/departments", methods=["GET", "POST"])
@role_required("admin")
def departments():
    form = DepartmentForm()
    if request.method == "POST":
        op = request.form.get("op")
        if op == "add" and form.validate_on_submit():
            code = form.code.data.strip().upper()
            if Department.query.filter((Department.name == form.name.data.strip()) | (Department.code == code)).first():
                flash("A department with that name or code already exists.", "danger")
            else:
                db.session.add(Department(name=form.name.data.strip(), code=code, description=form.description.data,
                                          contact_email=form.contact_email.data or None))
                db.session.commit()
                flash("Department added.", "success")
        elif op == "toggle":
            d = db.session.get(Department, request.form.get("department_id", type=int)) or abort(404)
            d.is_active = not d.is_active
            db.session.commit()
            flash(f"{d.name} {'activated' if d.is_active else 'deactivated'}.", "success")
        elif op == "map":
            cat = db.session.get(Category, request.form.get("category_id", type=int)) or abort(404)
            dept = db.session.get(Department, request.form.get("department_id", type=int)) or abort(400)
            bp_ = request.form.get("base_priority")
            if bp_ in ("Low", "Medium", "High", "Critical"):
                cat.base_priority = bp_
            cat.department_id = dept.department_id
            cat.dup_radius_m = max(10, min(2000, request.form.get("dup_radius_m", type=int) or cat.dup_radius_m))
            cat.dup_window_days = max(1, min(60, request.form.get("dup_window_days", type=int) or cat.dup_window_days))
            db.session.commit()
            flash(f"Category '{cat.name}' updated.", "success")
        elif op == "add":
            flash("Please correct the department form.", "danger")
        return redirect(url_for("admin.departments"))
    depts = Department.query.order_by(Department.department_id).all()
    cats = Category.query.order_by(Category.category_id).all()
    return render_template("admin/departments.html", form=form, depts=depts, cats=cats)


@bp.route("/officers", methods=["GET", "POST"])
@role_required("admin")
def officers():
    form = OfficerForm()
    form.department_id.choices = [(d.department_id, d.name) for d in Department.query.filter_by(is_active=True)]
    if request.method == "POST":
        op = request.form.get("op")
        if op == "add":
            if form.validate_on_submit():
                email = form.email.data.strip().lower()
                if User.query.filter_by(email=email).first():
                    flash("Email already in use.", "danger")
                else:
                    u = User(full_name=form.full_name.data.strip(), email=email, phone=form.phone.data or None,
                             role="officer", department_id=form.department_id.data)
                    u.set_password(form.password.data)
                    db.session.add(u)
                    db.session.commit()
                    flash("Officer account created.", "success")
            else:
                flash("Please correct the officer form: " +
                      "; ".join(f"{k}: {v[0]}" for k, v in form.errors.items()), "danger")
        elif op == "toggle":
            u = db.session.get(User, request.form.get("user_id", type=int)) or abort(404)
            if u.role != "officer":
                abort(400)
            u.is_active_flag = not u.is_active_flag  # deactivate instead of delete
            db.session.commit()
            flash(f"{u.full_name} {'activated' if u.is_active_flag else 'deactivated'}.", "success")
        elif op == "move":
            u = db.session.get(User, request.form.get("user_id", type=int)) or abort(404)
            d = db.session.get(Department, request.form.get("department_id", type=int)) or abort(400)
            if u.role != "officer":
                abort(400)
            u.department_id = d.department_id
            db.session.commit()
            flash(f"{u.full_name} moved to {d.name}.", "success")
        return redirect(url_for("admin.officers"))
    rows = []
    for o in User.query.filter_by(role="officer").order_by(User.department_id, User.full_name):
        open_n = (ComplaintAssignment.query.join(Complaint)
                  .filter(ComplaintAssignment.officer_id == o.user_id, ComplaintAssignment.is_current.is_(True),
                          Complaint.status.in_(("Assigned", "In Progress"))).count())
        rows.append((o, open_n))
    return render_template("admin/officers.html", form=form, rows=rows,
                           depts=Department.query.filter_by(is_active=True).all())


@bp.route("/escalations")
@role_required("admin")
def escalations():
    _run_sla()
    logs = EscalationLog.query.order_by(EscalationLog.escalated_at.desc()).all()
    return render_template("admin/escalations.html", logs=logs, scale=current_app.config["SLA_TIME_SCALE"])


@bp.route("/escalations/<int:eid>/ack", methods=["POST"])
@role_required("admin")
def ack_escalation(eid):
    e = db.session.get(EscalationLog, eid) or abort(404)
    if not e.acknowledged_at:
        e.acknowledged_by, e.acknowledged_at = current_user.user_id, now()
        db.session.commit()
    return redirect(url_for("admin.escalations"))


@bp.route("/run-sla", methods=["POST"])
@role_required("admin")
def run_sla():
    n = run_sla_check(current_app.config["SLA_HOURS"], current_app.config["SLA_TIME_SCALE"])
    flash(f"SLA monitor ran: {n} new escalation(s).", "info")
    return redirect(request.referrer or url_for("admin.dashboard"))


@bp.route("/duplicates")
@role_required("admin")
def duplicates():
    status = request.args.get("status", "PENDING")
    q = DuplicateFlag.query
    if status:
        q = q.filter_by(flag_status=status)
    return render_template("admin/duplicates.html", flags=q.order_by(DuplicateFlag.created_at.desc()).all(),
                           status=status)


@bp.route("/models")
@role_required("admin")
def models_page():
    rep = current_app.config["MODEL_DIR"].parent / "reports"

    def load(name):
        p = rep / name
        return json.loads(p.read_text()) if p.exists() else None

    figs = sorted(p.name for p in (rep / "figures").glob("*.png")) if (rep / "figures").exists() else []
    ai = current_app.extensions["ai_service"]
    return render_template("admin/models.html", text=load("text_results.json"), image=load("image_results.json"),
                           fusion=load("fusion_results.json"), figs=figs, ai=ai)


@bp.route("/models/figure/<name>")
@role_required("admin")
def model_figure(name):
    folder = current_app.config["MODEL_DIR"].parent / "reports" / "figures"
    if "/" in name or "\\" in name or not name.endswith(".png"):
        abort(404)
    return send_from_directory(folder, name)


@bp.route("/playground")
@role_required("admin")
def playground():
    return render_template("admin/playground.html")
