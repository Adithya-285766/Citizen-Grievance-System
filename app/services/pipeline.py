"""Algorithm 1 - ProcessComplaint (orchestrator) plus admin verification and
officer return flows (design doc 22.1-22.2).

The complaint row is committed BEFORE AI processing, so a failure in any later
step can never lose it: it is kept and sent to manual review (MODEL_ERROR).
"""
import logging
import uuid
from datetime import datetime

from flask import current_app

from ..extensions import db
from ..models import Category, Complaint, now
from . import fusion as F
from .duplicates import find_duplicates, open_duplicate_count
from .priority import assign_priority
from .routing import close_current_assignment, route_complaint
from .sla import compute_due
from .workflow import set_status

log = logging.getLogger(__name__)


def point_in_polygon(lat, lon, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        y1, x1 = poly[i]
        y2, x2 = poly[(i + 1) % n]
        if (y1 > lat) != (y2 > lat):
            x_cross = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < x_cross:
                inside = not inside
    return inside


def complaint_text(c):
    """Text the AI reads: title + description (the title often names the problem,
    e.g. title "Traffic signal not working", description "Blinking at main road")."""
    title = (c.title or "").strip()
    return f"{title}. {c.description}" if title else c.description


def _cat(name):
    return Category.query.filter_by(name=name).first()


def _apply_priority(c, category, actor_note=None):
    cfg = current_app.config
    dups = open_duplicate_count(c) if c.complaint_id else 0
    p, reason, rule = assign_priority(complaint_text(c), category.name, category.base_priority,
                                      cfg["URGENCY_GROUPS"], cfg["HAZARD_RULES"], dups)
    c.priority, c.priority_reason, c.priority_rule = p, reason, rule
    c.due_at = compute_due(c, cfg["SLA_HOURS"], cfg["SLA_TIME_SCALE"])


def submit_complaint(citizen, *, title, description, latitude, longitude, location_source,
                     area_name=None, address_text=None, image_filename=None):
    cfg = current_app.config
    in_area = point_in_polygon(latitude, longitude, cfg["SERVICE_AREA_POLYGON"])
    c = Complaint(complaint_code="TMP-" + uuid.uuid4().hex[:12], citizen_id=citizen.user_id, title=title,
                  description=description, latitude=latitude, longitude=longitude,
                  location_source=location_source, area_name=area_name, address_text=address_text,
                  image_path=image_filename, in_service_area=in_area, created_at=now())
    db.session.add(c)
    set_status(c, "Submitted", citizen, "Complaint submitted")
    db.session.flush()
    c.complaint_code = f"CGR-{c.created_at.year}-{c.complaint_id:06d}"
    db.session.commit()                     # saved: the complaint can no longer be lost

    try:
        process_complaint(c)
        db.session.commit()
    except Exception:
        log.exception("processing failed for %s", c.complaint_code)
        db.session.rollback()
        c = db.session.get(Complaint, c.complaint_id)
        _mark_model_error(c)
        db.session.commit()
    return c


def _mark_model_error(c):
    if c.status == "Submitted":
        set_status(c, "Under Verification", None, "AI processing failed - sent to manual review")
    c.needs_review, c.review_reason = True, F.R_MODEL_ERROR
    other = _cat("Other")
    if c.fused_category_id is None and other:
        c.fused_category_id = other.category_id
    if not c.priority_reason:
        c.priority, c.priority_reason, c.priority_rule = "Medium", "Default Medium (AI processing failed).", "DEFAULT"
        c.due_at = compute_due(c, current_app.config["SLA_HOURS"], current_app.config["SLA_TIME_SCALE"])


def process_complaint(c):
    """Algorithm 1 steps 1-13."""
    cfg = current_app.config
    ai = current_app.extensions["ai_service"]
    image_full = str(cfg["UPLOAD_FOLDER"] / c.image_path) if c.image_path else None

    try:
        r = ai.classify(complaint_text(c), image_full, in_area=c.in_service_area)
        fr = r["fusion"]
    except Exception:
        log.exception("AI classification failed")
        r, fr = None, None

    if fr is None:      # model error: try text alone, then manual review
        try:
            t = ai.predict_text(complaint_text(c))
            fr = F.FusionResult(t["category"], t["confidence"], F.TEXT_ONLY, True, F.R_MODEL_ERROR, t["probs"])
            r = {"text": t, "image": None, "ms": None}
        except Exception:
            set_status(c, "Under Verification", None, "AI processing failed - sent to manual review")
            _mark_model_error(c)
            return c

    t, img = r["text"], r["image"]
    c.text_category_id = _cat(t["category"]).category_id
    c.text_confidence, c.text_probs = t["confidence"], t["probs"]
    if img:
        c.image_quality, c.image_quality_info = img["quality"], img["quality_info"]
        if img["category"]:
            c.image_category_id = _cat(img["category"]).category_id
            c.image_confidence = round(img["confidence"], 4)
            c.image_probs = {k: round(v, 4) for k, v in img["probs"].items()}
    elif c.image_path and r.get("image_error"):
        c.image_quality = "INVALID"
    fused_cat = _cat(fr.category)
    c.fused_category_id, c.fused_confidence, c.fused_probs = fused_cat.category_id, fr.confidence, fr.probs
    c.fusion_mode, c.needs_review, c.review_reason = fr.mode, fr.needs_review, fr.reason
    c.model_version, c.processing_ms = ai.version, r.get("ms")

    note = f"AI: {fr.category} ({fr.confidence:.0%}, {fr.mode})"
    note += f" - manual review: {F.REVIEW_REASON_TEXT[fr.reason]}" if fr.needs_review else ""
    set_status(c, "Under Verification", None, note)
    db.session.flush()

    # duplicates first so that "community impact" can use the flag count (Alg. 3 step 7)
    find_duplicates(c, fused_cat, ai.text, cfg["DUP_NEAR_M"], cfg["DUP_TEXT_THRESHOLD"], cfg["DUP_MAX_FLAGS"])
    db.session.flush()
    _apply_priority(c, fused_cat)

    if not fr.needs_review:
        route_complaint(c, fused_cat, None)
    return c


def verify_complaint(c, admin, action, category_name=None, remark=None):
    """Admin review queue: confirm / correct (then route) or reject (reason mandatory)."""
    if c.status != "Under Verification":
        raise ValueError("Only complaints under verification can be reviewed")
    if action == "reject":
        set_status(c, "Rejected", admin, remark)
        c.verified_by, c.verified_at = admin.user_id, now()
        return c
    cat = _cat(category_name) if category_name else c.effective_category
    if cat is None:
        raise ValueError("Unknown category")
    previous = c.effective_category
    changed = previous is None or cat.category_id != previous.category_id
    c.verified_by, c.verified_at = admin.user_id, now()
    if changed:
        c.category_corrected = True
        c.final_category_id = cat.category_id
        db.session.flush()
        ai = current_app.extensions["ai_service"]
        cfg = current_app.config
        existing = {f.matched_complaint_id for f in c.duplicate_flags}
        for f in find_duplicates(c, cat, ai.text, cfg["DUP_NEAR_M"], cfg["DUP_TEXT_THRESHOLD"], cfg["DUP_MAX_FLAGS"]):
            if f.matched_complaint_id in existing:
                db.session.expunge(f)
        db.session.flush()
    _apply_priority(c, cat)
    verb = "corrected to" if changed else "confirmed as"
    msg = f"Category {verb} {cat.name} by admin" + (f": {remark}" if remark else "")
    route_complaint(c, cat, admin, remark=msg, assignment_type="MANUAL")
    return c


def return_misrouted(c, officer, remark):
    set_status(c, "Under Verification", officer, f"Returned as misrouted: {remark}" if remark else None)
    close_current_assignment(c)
    c.needs_review, c.review_reason = True, F.R_MISROUTED
    return c


def override_priority(c, user, priority, reason):
    if priority not in ("Low", "Medium", "High", "Critical"):
        raise ValueError("invalid priority")
    if not (reason or "").strip():
        raise ValueError("A reason is required to override priority")
    old = c.priority
    c.priority, c.priority_rule = priority, "MANUAL"
    c.priority_reason = (c.priority_reason or "") + f" Overridden {old} -> {priority} by {user.full_name} " \
                                                     f"({user.role}) on {datetime.now():%d %b %Y %H:%M}: {reason.strip()}."
    cfg = current_app.config
    c.due_at = compute_due(c, cfg["SLA_HOURS"], cfg["SLA_TIME_SCALE"])
    if c.escalation_level == 0:
        c.is_overdue = False


def reprioritize_open_complaints():
    """Re-run the priority engine on open complaints (e.g. after the rules in
    config.py change).  Manual overrides (priority_rule == MANUAL) are kept.
    Returns [(code, old, new)] for complaints whose priority changed."""
    changed = []
    for c in Complaint.query.filter(Complaint.status.in_(("Submitted", "Under Verification", "Assigned",
                                                          "In Progress"))).all():
        cat = c.effective_category
        if cat is None or c.priority_rule == "MANUAL":
            continue
        old = c.priority
        _apply_priority(c, cat)
        if c.priority != old:
            changed.append((c.complaint_code, old, c.priority))
    db.session.commit()
    return changed
