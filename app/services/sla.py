"""M4 SLA monitor and escalation (design doc 23.11, Algorithm 6).

due_at = created_at + SLA(priority).  Level 1: deadline passed.  Level 2: overdue
by a further 50 % of the SLA period.  The UNIQUE(complaint_id, level) constraint
plus escalation_level guarantee no repeated escalation rows.
SLA values are project-defined simulations, not official service levels.
"""
import logging
from datetime import timedelta

from ..extensions import db
from ..models import OPEN_STATUSES, Complaint, EscalationLog, now

log = logging.getLogger(__name__)


def sla_delta(priority, sla_hours, scale=1.0):
    return timedelta(hours=sla_hours[priority] / max(scale, 1e-9))


def compute_due(complaint, sla_hours, scale=1.0):
    return complaint.created_at + sla_delta(complaint.priority, sla_hours, scale)


def run_sla_check(sla_hours, scale=1.0, current_time=None):
    """Algorithm 6.  Returns the number of new escalation rows."""
    t = current_time or now()
    created = 0
    open_c = Complaint.query.filter(Complaint.status.in_(OPEN_STATUSES), Complaint.due_at.isnot(None)).all()
    for c in open_c:
        if t > c.due_at and c.escalation_level == 0:
            c.is_overdue = True
            c.escalation_level = 1
            db.session.add(EscalationLog(complaint_id=c.complaint_id, level=1, reason="deadline passed",
                                         priority_at_time=c.priority, due_at=c.due_at, escalated_to_role="OFFICER"))
            created += 1
        if c.escalation_level == 1 and t > c.due_at + 0.5 * sla_delta(c.priority, sla_hours, scale):
            c.escalation_level = 2
            db.session.add(EscalationLog(complaint_id=c.complaint_id, level=2, reason="overdue beyond grace period",
                                         priority_at_time=c.priority, due_at=c.due_at, escalated_to_role="ADMIN"))
            created += 1
    db.session.commit()
    if created:
        log.info("SLA monitor: %d escalation(s) recorded", created)
    return created


def start_scheduler(app):
    """APScheduler background job inside the Flask process (every N minutes)."""
    from apscheduler.schedulers.background import BackgroundScheduler

    sched = BackgroundScheduler(daemon=True)

    def job():
        with app.app_context():
            try:
                run_sla_check(app.config["SLA_HOURS"], app.config["SLA_TIME_SCALE"])
            except Exception:
                db.session.rollback()
                log.exception("SLA monitor failed")

    interval = app.config["SLA_CHECK_MINUTES"]
    if app.config["SLA_TIME_SCALE"] > 1:  # demo mode: check every minute
        interval = 1
    sched.add_job(job, "interval", minutes=interval, id="sla_monitor", next_run_time=now())
    sched.start()
    return sched
