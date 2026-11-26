"""M5 analytics - JSON summaries for the Chart.js admin dashboard (all values are
computed live from the database; nothing is hard-coded)."""
from collections import OrderedDict
from datetime import timedelta

from sqlalchemy import func

from ..extensions import db
from ..models import (OPEN_STATUSES, PRIORITIES, STATUSES, Category, Complaint, ComplaintAssignment, Department,
                      DuplicateFlag, EscalationLog, now)


def totals(query=None):
    q = query if query is not None else Complaint.query
    return {
        "total": q.count(),
        "open": q.filter(Complaint.status.in_(OPEN_STATUSES)).count(),
        "in_review": q.filter(Complaint.status == "Under Verification").count(),
        "resolved": q.filter(Complaint.status == "Resolved").count(),
        "rejected": q.filter(Complaint.status == "Rejected").count(),
        "overdue": q.filter(Complaint.is_overdue.is_(True), Complaint.status.in_(OPEN_STATUSES)).count(),
        "duplicates_pending": DuplicateFlag.query.filter_by(flag_status="PENDING").count(),
        "escalations": EscalationLog.query.count(),
    }


def _effective_category_rows():
    cat_id = func.coalesce(Complaint.final_category_id, Complaint.fused_category_id)
    return (db.session.query(Category.name, func.count(Complaint.complaint_id))
            .outerjoin(Complaint, cat_id == Category.category_id)
            .group_by(Category.name).order_by(Category.category_id).all())


def stats():
    by_category = OrderedDict(_effective_category_rows())
    dept_rows = (db.session.query(Department.name, func.count(ComplaintAssignment.assignment_id))
                 .outerjoin(ComplaintAssignment, (ComplaintAssignment.department_id == Department.department_id)
                            & ComplaintAssignment.is_current.is_(True))
                 .group_by(Department.name).order_by(Department.department_id).all())
    by_priority = OrderedDict((p, Complaint.query.filter_by(priority=p).count()) for p in reversed(PRIORITIES))
    by_status = OrderedDict((s, Complaint.query.filter_by(status=s).count()) for s in STATUSES)

    # complaints over the last 30 days
    start = (now() - timedelta(days=29)).replace(hour=0, minute=0, second=0, microsecond=0)
    days = OrderedDict(((start + timedelta(days=i)).strftime("%d %b"), 0) for i in range(30))
    for (created,) in db.session.query(Complaint.created_at).filter(Complaint.created_at >= start):
        k = created.strftime("%d %b")
        if k in days:
            days[k] += 1

    # average resolution time (hours) per department - the base paper's metric
    resolved = (db.session.query(Department.name, Complaint.created_at, Complaint.resolved_at)
                .join(ComplaintAssignment, (ComplaintAssignment.complaint_id == Complaint.complaint_id)
                      & ComplaintAssignment.is_current.is_(True))
                .join(Department, Department.department_id == ComplaintAssignment.department_id)
                .filter(Complaint.status == "Resolved", Complaint.resolved_at.isnot(None)).all())
    agg = {}
    for dept, c, r in resolved:
        agg.setdefault(dept, []).append((r - c).total_seconds() / 3600)
    avg_res = OrderedDict((d, round(sum(v) / len(v), 2)) for d, v in sorted(agg.items()))

    fusion_modes = OrderedDict(db.session.query(Complaint.fusion_mode, func.count())
                               .filter(Complaint.fusion_mode.isnot(None)).group_by(Complaint.fusion_mode).all())
    conf = [c for (c,) in db.session.query(Complaint.fused_confidence).filter(Complaint.fused_confidence.isnot(None))]
    bins = [0] * 10
    for v in conf:
        bins[min(int(v * 10), 9)] += 1
    return {
        "totals": totals(),
        "by_category": by_category, "by_department": OrderedDict(dept_rows), "by_priority": by_priority,
        "by_status": by_status, "over_time": days, "avg_resolution_hours": avg_res,
        "fusion_modes": fusion_modes,
        "confidence_hist": OrderedDict((f"{i/10:.1f}-{(i+1)/10:.1f}", bins[i]) for i in range(10)),
    }
