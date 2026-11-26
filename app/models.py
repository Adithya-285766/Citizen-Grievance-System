"""SQLAlchemy tables (design doc Section 25, Tables 18-25).

Eight tables: Users, Departments, Categories, Complaints, Complaint_Assignments,
Complaint_Status_History, Duplicate_Flags, Escalation_Logs.
No hard deletes: users/departments are deactivated, complaints are only
rejected or resolved; history, flag and escalation tables are append-only.
"""
from datetime import datetime

from flask_login import UserMixin
from sqlalchemy import CheckConstraint, Index, UniqueConstraint, event
from sqlalchemy.engine import Engine
from werkzeug.security import check_password_hash, generate_password_hash

from .extensions import db

ROLES = ("citizen", "officer", "admin")
PRIORITIES = ("Low", "Medium", "High", "Critical")
STATUSES = ("Submitted", "Under Verification", "Assigned", "In Progress", "Resolved", "Rejected")
OPEN_STATUSES = ("Submitted", "Under Verification", "Assigned", "In Progress")


def now():
    return datetime.now()


@event.listens_for(Engine, "connect")
def _sqlite_fk_on(dbapi_conn, _record):
    """PRAGMA foreign_keys = ON (Section 25.3)."""
    try:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()
    except Exception:
        pass


def _in(values):
    return "(" + ",".join(f"'{v}'" for v in values) + ")"


class Department(db.Model):
    __tablename__ = "departments"
    department_id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), unique=True, nullable=False)
    code = db.Column(db.String(5), unique=True, nullable=False)
    description = db.Column(db.Text)
    contact_email = db.Column(db.String(120))
    is_active = db.Column(db.Boolean, default=True, nullable=False)

    officers = db.relationship("User", back_populates="department")
    categories = db.relationship("Category", back_populates="department")


class User(UserMixin, db.Model):
    __tablename__ = "users"
    user_id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(80), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    phone = db.Column(db.String(15))
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(10), nullable=False, default="citizen")
    department_id = db.Column(db.Integer, db.ForeignKey("departments.department_id"))
    is_active_flag = db.Column("is_active", db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=now, nullable=False)

    department = db.relationship("Department", back_populates="officers")
    __table_args__ = (CheckConstraint(f"role IN {_in(ROLES)}", name="ck_user_role"),)

    def get_id(self):
        return str(self.user_id)

    @property
    def is_active(self):  # Flask-Login: deactivated users cannot log in
        return bool(self.is_active_flag)

    def set_password(self, raw):
        self.password_hash = generate_password_hash(raw)  # salted scrypt/pbkdf2 hash

    def check_password(self, raw):
        return check_password_hash(self.password_hash, raw)


class Category(db.Model):
    __tablename__ = "categories"
    category_id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(40), unique=True, nullable=False)
    department_id = db.Column(db.Integer, db.ForeignKey("departments.department_id"), nullable=False)
    base_priority = db.Column(db.String(8), nullable=False, default="Low")
    image_supported = db.Column(db.Boolean, default=False, nullable=False)
    dup_radius_m = db.Column(db.Integer, default=100, nullable=False)
    dup_window_days = db.Column(db.Integer, default=7, nullable=False)

    department = db.relationship("Department", back_populates="categories")
    __table_args__ = (CheckConstraint(f"base_priority IN {_in(PRIORITIES)}", name="ck_cat_priority"),)


class Complaint(db.Model):
    __tablename__ = "complaints"
    complaint_id = db.Column(db.Integer, primary_key=True)
    complaint_code = db.Column(db.String(20), unique=True, nullable=False)
    citizen_id = db.Column(db.Integer, db.ForeignKey("users.user_id"), nullable=False)
    title = db.Column(db.String(120))
    description = db.Column(db.Text, nullable=False)
    image_path = db.Column(db.String(255))          # random file name inside UPLOAD_FOLDER
    image_quality = db.Column(db.String(8))         # OK / LOW / INVALID
    image_quality_info = db.Column(db.JSON)
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    location_source = db.Column(db.String(5), nullable=False, default="GPS")  # GPS / MAP / AREA
    area_name = db.Column(db.String(80))
    address_text = db.Column(db.String(200))
    in_service_area = db.Column(db.Boolean, default=True, nullable=False)

    # AI outputs (stored for transparency and reproducibility)
    text_category_id = db.Column(db.Integer, db.ForeignKey("categories.category_id"))
    text_confidence = db.Column(db.Float)
    text_probs = db.Column(db.JSON)
    image_category_id = db.Column(db.Integer, db.ForeignKey("categories.category_id"))
    image_confidence = db.Column(db.Float)
    image_probs = db.Column(db.JSON)
    fused_category_id = db.Column(db.Integer, db.ForeignKey("categories.category_id"))
    fused_confidence = db.Column(db.Float)
    fused_probs = db.Column(db.JSON)
    fusion_mode = db.Column(db.String(24))
    needs_review = db.Column(db.Boolean, default=False, nullable=False)
    review_reason = db.Column(db.String(20))
    model_version = db.Column(db.String(60))
    processing_ms = db.Column(db.Float)

    # verification
    final_category_id = db.Column(db.Integer, db.ForeignKey("categories.category_id"))
    verified_by = db.Column(db.Integer, db.ForeignKey("users.user_id"))
    verified_at = db.Column(db.DateTime)
    category_corrected = db.Column(db.Boolean, default=False, nullable=False)  # kept for retraining

    priority = db.Column(db.String(8), nullable=False, default="Low")
    priority_reason = db.Column(db.Text)
    priority_rule = db.Column(db.String(40))
    status = db.Column(db.String(20), nullable=False, default="Submitted")
    due_at = db.Column(db.DateTime)
    is_overdue = db.Column(db.Boolean, default=False, nullable=False)
    escalation_level = db.Column(db.Integer, default=0, nullable=False)
    parent_complaint_id = db.Column(db.Integer, db.ForeignKey("complaints.complaint_id"))

    created_at = db.Column(db.DateTime, default=now, nullable=False)
    updated_at = db.Column(db.DateTime, default=now, onupdate=now, nullable=False)
    resolved_at = db.Column(db.DateTime)

    citizen = db.relationship("User", foreign_keys=[citizen_id])
    verifier = db.relationship("User", foreign_keys=[verified_by])
    text_category = db.relationship("Category", foreign_keys=[text_category_id])
    image_category = db.relationship("Category", foreign_keys=[image_category_id])
    fused_category = db.relationship("Category", foreign_keys=[fused_category_id])
    final_category = db.relationship("Category", foreign_keys=[final_category_id])
    parent = db.relationship("Complaint", remote_side=[complaint_id])
    assignments = db.relationship("ComplaintAssignment", back_populates="complaint",
                                  order_by="ComplaintAssignment.assigned_at")
    history = db.relationship("ComplaintStatusHistory", back_populates="complaint",
                              order_by="ComplaintStatusHistory.history_id")
    escalations = db.relationship("EscalationLog", back_populates="complaint", order_by="EscalationLog.level")

    __table_args__ = (
        CheckConstraint(f"priority IN {_in(PRIORITIES)}", name="ck_complaint_priority"),
        CheckConstraint(f"status IN {_in(STATUSES)}", name="ck_complaint_status"),
        CheckConstraint("location_source IN ('GPS','MAP','AREA')", name="ck_location_source"),
        CheckConstraint("latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180", name="ck_latlon"),
        Index("ix_complaints_status", "status"),
        Index("ix_complaints_cat_created", "final_category_id", "created_at"),
        Index("ix_complaints_latlon", "latitude", "longitude"),
        Index("ix_complaints_due", "due_at"),
    )

    # helpers
    @property
    def effective_category(self):
        return self.final_category or self.fused_category

    @property
    def current_assignment(self):
        for a in reversed(self.assignments):
            if a.is_current:
                return a
        return None

    @property
    def department(self):
        a = self.current_assignment
        return a.department if a else None

    @property
    def is_open(self):
        return self.status in OPEN_STATUSES

    # ---- progress / expected resolution (shown as progress bars) ----
    STAGES = ("Submitted", "Under Verification", "Assigned", "In Progress", "Resolved")
    STAGE_PCT = {"Submitted": 10, "Under Verification": 25, "Assigned": 50, "In Progress": 75, "Resolved": 100,
                 "Rejected": 100}

    @property
    def progress_pct(self):
        return self.STAGE_PCT.get(self.status, 0)

    @property
    def stage_index(self):
        return self.STAGES.index(self.status) if self.status in self.STAGES else len(self.STAGES) - 1

    @property
    def sla_elapsed_pct(self):
        """Share of the SLA window already used (0-100+, capped at 100 for display)."""
        if not self.due_at:
            return 0
        end = self.resolved_at or now()
        total = (self.due_at - self.created_at).total_seconds()
        if total <= 0:
            return 100
        return max(0, min(100, round((end - self.created_at).total_seconds() / total * 100)))

    @property
    def time_to_due(self):
        """Seconds until the expected resolution time (negative when overdue)."""
        return (self.due_at - now()).total_seconds() if self.due_at else None

    @property
    def resolution_hours(self):
        if self.resolved_at:
            return (self.resolved_at - self.created_at).total_seconds() / 3600
        return None


class ComplaintAssignment(db.Model):
    __tablename__ = "complaint_assignments"
    assignment_id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaints.complaint_id"), nullable=False)
    department_id = db.Column(db.Integer, db.ForeignKey("departments.department_id"), nullable=False)
    officer_id = db.Column(db.Integer, db.ForeignKey("users.user_id"))
    assigned_by = db.Column(db.Integer, db.ForeignKey("users.user_id"))  # NULL = system
    assignment_type = db.Column(db.String(8), nullable=False, default="AUTO")
    assigned_at = db.Column(db.DateTime, default=now, nullable=False)
    is_current = db.Column(db.Boolean, default=True, nullable=False)
    remarks = db.Column(db.Text)

    complaint = db.relationship("Complaint", back_populates="assignments")
    department = db.relationship("Department")
    officer = db.relationship("User", foreign_keys=[officer_id])
    assigner = db.relationship("User", foreign_keys=[assigned_by])
    __table_args__ = (
        CheckConstraint("assignment_type IN ('AUTO','MANUAL','REASSIGN')", name="ck_assign_type"),
        Index("ix_assign_officer_current", "officer_id", "is_current"),
    )


class ComplaintStatusHistory(db.Model):
    __tablename__ = "complaint_status_history"
    history_id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaints.complaint_id"), nullable=False)
    old_status = db.Column(db.String(20))
    new_status = db.Column(db.String(20), nullable=False)
    changed_by = db.Column(db.Integer, db.ForeignKey("users.user_id"))  # NULL = system
    changed_at = db.Column(db.DateTime, default=now, nullable=False)
    remark = db.Column(db.Text)

    complaint = db.relationship("Complaint", back_populates="history")
    actor = db.relationship("User")


class DuplicateFlag(db.Model):
    __tablename__ = "duplicate_flags"
    flag_id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaints.complaint_id"), nullable=False)
    matched_complaint_id = db.Column(db.Integer, db.ForeignKey("complaints.complaint_id"), nullable=False)
    text_similarity = db.Column(db.Float)
    distance_m = db.Column(db.Float)
    hours_apart = db.Column(db.Float)
    dup_score = db.Column(db.Float)
    flag_status = db.Column(db.String(10), nullable=False, default="PENDING")
    reviewed_by = db.Column(db.Integer, db.ForeignKey("users.user_id"))
    reviewed_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=now, nullable=False)

    complaint = db.relationship("Complaint", foreign_keys=[complaint_id], backref="duplicate_flags")
    matched = db.relationship("Complaint", foreign_keys=[matched_complaint_id])
    reviewer = db.relationship("User")
    __table_args__ = (
        UniqueConstraint("complaint_id", "matched_complaint_id", name="uq_dup_pair"),
        CheckConstraint("flag_status IN ('PENDING','CONFIRMED','DISMISSED')", name="ck_flag_status"),
    )


class EscalationLog(db.Model):
    __tablename__ = "escalation_logs"
    escalation_id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaints.complaint_id"), nullable=False)
    level = db.Column(db.Integer, nullable=False)
    reason = db.Column(db.String(80))
    priority_at_time = db.Column(db.String(8))
    due_at = db.Column(db.DateTime)
    escalated_to_role = db.Column(db.String(8))
    escalated_at = db.Column(db.DateTime, default=now, nullable=False)
    acknowledged_by = db.Column(db.Integer, db.ForeignKey("users.user_id"))
    acknowledged_at = db.Column(db.DateTime)

    complaint = db.relationship("Complaint", back_populates="escalations")
    __table_args__ = (
        UniqueConstraint("complaint_id", "level", name="uq_escalation_level"),  # no repeated escalations
        CheckConstraint("level IN (1, 2)", name="ck_escalation_level"),
    )
