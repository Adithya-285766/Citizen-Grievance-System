"""13-17 + end-to-end: routing, lifecycle, SLA escalation, admin verification,
citizen tracking, uploads, and the complete workflow through HTTP."""
import io
from datetime import timedelta

import pytest

from conftest import (ADMIN, CITIZEN, OFFICER_PES, OFFICER_RID, OFFICER_TEC, image_file, login, logout,
                      pick_test_image, submit)


def _c(code):
    from app.models import Complaint
    return Complaint.query.filter_by(complaint_code=code).one()


def test_department_routing_and_least_loaded_officer(client, ctx):
    from app.models import User
    login(client, *CITIZEN)
    codes = [submit(client, f"Pothole {i}", f"Deep pothole number {i} on the road, vehicles getting damaged badly.",
                    12.90 + i * 0.01, 77.55)[1] for i in range(4)]
    officers = {_c(c).current_assignment.officer.email for c in codes}
    assert all(_c(c).current_assignment.department.code == "RID" for c in codes)
    rid = {u.email for u in User.query.filter_by(role="officer").all() if u.department.code == "RID"}
    assert officers == rid                       # load is spread over both RID officers
    c0 = _c(codes[0])
    assert c0.current_assignment.officer.full_name in c0.history[-1].remark   # timeline names the officer


def test_electrical_hazard_is_critical_and_routed(client, ctx):
    login(client, *CITIZEN)
    _, code = submit(client, "Live wire", "A live wire is hanging from the electric pole near the school gate.")
    c = _c(code)
    assert c.priority == "Critical" and c.priority_rule == "H1"
    assert c.status == "Assigned" and c.department.code == "PES"
    assert c.due_at - c.created_at == timedelta(hours=24)


def test_lifecycle_transitions_and_history(client, ctx):
    login(client, *CITIZEN)
    _, code = submit(client, "Signal", "The traffic signal at the junction is not working since morning, total chaos.")
    logout(client)
    login(client, *OFFICER_TEC)
    # resolving before starting is not allowed
    client.post(f"/officer/complaints/{code}/status", data={"action": "resolve", "remark": "done"})
    assert _c(code).status == "Assigned"
    client.post(f"/officer/complaints/{code}/status", data={"action": "start"})
    assert _c(code).status == "In Progress"
    client.post(f"/officer/complaints/{code}/status", data={"action": "resolve", "remark": ""})   # remark mandatory
    assert _c(code).status == "In Progress"
    client.post(f"/officer/complaints/{code}/status", data={"action": "resolve", "remark": "Signal controller replaced"})
    c = _c(code)
    assert c.status == "Resolved" and c.resolved_at is not None
    path = [(h.old_status, h.new_status) for h in c.history]
    assert path == [(None, "Submitted"), ("Submitted", "Under Verification"), ("Under Verification", "Assigned"),
                    ("Assigned", "In Progress"), ("In Progress", "Resolved")]
    assert c.history[-1].actor.email == OFFICER_TEC[0]


def test_workflow_state_machine_unit(ctx):
    from app.models import Complaint, User
    from app.services.workflow import TransitionError, set_status
    officer = User.query.filter_by(role="officer").first()
    c = Complaint.query.first()
    assert c is None
    from app.extensions import db
    citizen = User.query.filter_by(role="citizen").first()
    c = Complaint(complaint_code="T-1", citizen_id=citizen.user_id, description="x" * 20, latitude=12.9, longitude=77.6)
    db.session.add(c)
    set_status(c, "Submitted", citizen)
    with pytest.raises(TransitionError):
        set_status(c, "Resolved", officer, "skip")          # invalid jump
    with pytest.raises(TransitionError):
        set_status(c, "Under Verification", officer)        # wrong actor (system only)
    set_status(c, "Under Verification", None)
    with pytest.raises(TransitionError):
        set_status(c, "Rejected", User.query.filter_by(role="admin").first(), "")   # reason mandatory


def test_officer_rejects_with_reason_and_returns_misrouted(client, ctx):
    login(client, *CITIZEN)
    _, a = submit(client, "Pothole", "Deep pothole on the main road near the bus stop, bikes are skidding.")
    _, b = submit(client, "Pothole 2", "Another deep pothole near the temple on the main road, cars are damaged.",
                  12.99, 77.61)
    logout(client)
    login(client, *OFFICER_RID)
    client.post(f"/officer/complaints/{a}/status", data={"action": "reject", "remark": ""})
    assert _c(a).status == "Assigned"
    client.post(f"/officer/complaints/{a}/status", data={"action": "reject", "remark": "Private property, not civic"})
    assert _c(a).status == "Rejected"
    client.post(f"/officer/complaints/{b}/status", data={"action": "return", "remark": "This is a drainage issue"})
    cb = _c(b)
    assert cb.status == "Under Verification" and cb.review_reason == "MISROUTED" and cb.current_assignment is None


def test_low_confidence_goes_to_manual_review_and_admin_verifies(client, ctx):
    login(client, *CITIZEN)
    _, code = submit(client, "Problem", "Something is wrong on our street near the park, please send someone to check.")
    c = _c(code)
    assert c.status == "Under Verification" and c.needs_review
    assert c.review_reason in ("LOW_CONFIDENCE", "OTHER_CATEGORY")
    assert c.current_assignment is None                  # held, not routed
    logout(client)
    login(client, *ADMIN)
    assert client.get("/admin/review").status_code == 200
    target, dept = ("Streetlight", "SLD") if c.fused_category.name != "Streetlight" else ("Fallen Tree", "HTC")
    r = client.post(f"/admin/review/{code}", data={"action": "correct", "category": target, "remark": "checked"})
    assert r.status_code == 302
    c = _c(code)
    assert c.status == "Assigned" and c.final_category.name == target and c.category_corrected
    assert c.department.code == dept and c.verified_by is not None


def test_admin_rejects_with_reason(client, ctx):
    login(client, *CITIZEN)
    _, code = submit(client, "Dogs", "Stray dogs are chasing people in our lane every night, children are scared.")
    logout(client)
    login(client, *ADMIN)
    client.post(f"/admin/review/{code}", data={"action": "reject", "remark": ""})
    assert _c(code).status == "Under Verification"
    client.post(f"/admin/review/{code}", data={"action": "reject", "remark": "Not handled by this system"})
    assert _c(code).status == "Rejected"


def test_out_of_area_goes_to_review(client, ctx):
    login(client, *CITIZEN)
    _, code = submit(client, "Pothole", "Deep pothole on the main road, two wheelers are skidding.", 19.07, 72.87)
    c = _c(code)
    assert not c.in_service_area and c.review_reason == "OUT_OF_AREA" and c.status == "Under Verification"


def test_sla_escalation_levels_without_duplicates(client, ctx):
    from app.models import EscalationLog
    from app.services.sla import run_sla_check
    from config import Config
    login(client, *CITIZEN)
    _, code = submit(client, "Signal", "The traffic signal at the junction is not working, vehicles jumping.")
    c = _c(code)
    sla = Config.SLA_HOURS
    assert run_sla_check(sla, 1.0, c.due_at - timedelta(minutes=1)) == 0
    assert run_sla_check(sla, 1.0, c.due_at + timedelta(minutes=1)) == 1
    assert run_sla_check(sla, 1.0, c.due_at + timedelta(minutes=2)) == 0          # no repeated level-1 row
    late = c.due_at + timedelta(hours=sla[c.priority] * 0.5 + 0.1)
    assert run_sla_check(sla, 1.0, late) == 1
    assert run_sla_check(sla, 1.0, late + timedelta(days=5)) == 0
    c = _c(code)
    assert c.is_overdue and c.escalation_level == 2
    assert [e.level for e in EscalationLog.query.filter_by(complaint_id=c.complaint_id)] == [1, 2]


def test_upload_validation(client, ctx):
    from app.models import Complaint
    login(client, *CITIZEN)
    r, code = submit(client, "Garbage", "Garbage heap near the market is overflowing and stinking.",
                     photo=(io.BytesIO(b"MZ fake exe content"), "evil.jpg"))
    assert r.status_code == 400 and code is None and b"not a JPG/PNG" in r.data
    r, code = submit(client, "Garbage", "Garbage heap near the market is overflowing and stinking.",
                     photo=(io.BytesIO(b"hello"), "notes.txt"))
    assert r.status_code == 400 and b"Only JPG or PNG" in r.data
    assert Complaint.query.count() == 0


def test_model_failure_still_saves_complaint(client, ctx, monkeypatch, ai):
    def boom(*a, **k):
        raise RuntimeError("simulated model crash")
    monkeypatch.setattr(ai, "classify", boom)
    monkeypatch.setattr(ai, "predict_text", boom)
    login(client, *CITIZEN)
    _, code = submit(client, "Pothole", "Deep pothole on the main road near the bus stop, bikes are skidding.")
    c = _c(code)
    assert c.status == "Under Verification" and c.review_reason == "MODEL_ERROR"


def test_complete_workflow_end_to_end(client, ctx, ai):
    """Citizen submits (with photo if the image model exists) -> AI -> fusion ->
    priority -> duplicate check -> routing -> officer -> citizen tracks -> admin monitors."""
    login(client, *CITIZEN)
    img = pick_test_image(ai, "Road_Pothole")[0] if ai.image else None
    photo = image_file(img) if img is not None else None
    r, code = submit(client, "Pothole near school", "Huge pothole on the road in front of the school, a bike rider fell.",
                     photo=photo)
    assert r.status_code == 302 and code
    c = _c(code)
    assert c.text_category.name == "Road/Pothole" and c.text_probs
    if photo:
        assert c.image_quality == "OK" and c.image_probs and c.fusion_mode == "FUSED"
    assert c.priority in ("High", "Critical") and c.priority_reason
    assert c.status == "Assigned" and c.department.code == "RID"
    page = client.get(f"/complaints/{code}?new=1")
    assert page.status_code == 200 and code.encode() in page.data
    if photo:
        assert client.get(f"/media/complaint/{code}").status_code == 200
    logout(client)

    officer_email = c.current_assignment.officer.email
    login(client, officer_email, "Officer@123")
    q = client.get("/officer/queue")
    assert code.encode() in q.data
    client.post(f"/officer/complaints/{code}/status", data={"action": "start", "remark": "Crew dispatched"})
    client.post(f"/officer/complaints/{code}/status", data={"action": "resolve", "remark": "Pothole patched"})
    logout(client)

    login(client, *CITIZEN)
    page = client.get(f"/complaints/{code}")
    assert b"Resolved" in page.data and b"Pothole patched" in page.data
    logout(client)

    login(client, *ADMIN)
    s = client.get("/api/stats").get_json()
    assert s["totals"]["resolved"] == 1 and s["by_status"]["Resolved"] == 1
    assert s["by_category"]["Road/Pothole"] == 1
    assert "Roads & Infrastructure Department" in s["avg_resolution_hours"]
    assert client.get("/admin/dashboard").status_code == 200
    assert client.get("/admin/models").status_code == 200


def test_other_officer_department_cannot_update(client, ctx):
    login(client, *CITIZEN)
    _, code = submit(client, "Pothole", "Deep pothole on the main road near the bus stop, bikes are skidding.")
    logout(client)
    login(client, *OFFICER_PES)
    assert client.post(f"/officer/complaints/{code}/status", data={"action": "start"}).status_code == 403
    assert _c(code).status == "Assigned"


def test_progress_and_expected_resolution_shown(client, ctx):
    """Progress bar % follows the lifecycle; the expected-resolution date is shown."""
    login(client, *CITIZEN)
    _, code = submit(client, "Signal", "The traffic signal at the junction is not working since morning, total chaos.")
    c = _c(code)
    assert c.status == "Assigned" and c.progress_pct == 50 and 0 <= c.sla_elapsed_pct < 5
    assert 0 < c.time_to_due <= 96 * 3600                     # High priority -> 3-4 day window, deadline 96 h
    page = client.get(f"/complaints/{code}").data.decode()
    assert "Expected to be addressed" in page and 'style="width: 50%"' in page
    assert "Progress / expected by" in client.get("/complaints/mine").data.decode()
    logout(client)
    login(client, *OFFICER_TEC)
    client.post(f"/officer/complaints/{code}/status", data={"action": "start"})
    assert _c(code).progress_pct == 75
    client.post(f"/officer/complaints/{code}/status", data={"action": "resolve", "remark": "fixed"})
    c = _c(code)
    assert c.progress_pct == 100 and c.resolution_hours is not None
    assert "Resolved on" in client.get(f"/officer/complaints/{code}").data.decode()


@pytest.mark.parametrize("text,priority,hours", [
    ("A live wire is hanging from the electric pole near the school gate.", "Critical", 24),
    ("The traffic signal at the junction is not working since morning.", "High", 96),
])
def test_new_sla_windows(client, ctx, text, priority, hours):
    """Critical 24 h; High 3-4 days (deadline 4 d); Medium 8-10 d; Low 14-15 d."""
    from config import Config
    assert Config.SLA_WINDOW_HOURS == {"Critical": (24, 24), "High": (72, 96), "Medium": (192, 240), "Low": (336, 360)}
    login(client, *CITIZEN)
    _, code = submit(client, "Issue", text)
    c = _c(code)
    assert c.priority == priority and c.due_at - c.created_at == timedelta(hours=hours)
    page = client.get(f"/complaints/{code}").data.decode()
    assert ("3-4 days" in page) if priority == "High" else ("24 hours" in page)


def test_title_is_used_by_the_ai(client, ctx):
    """Real case CGR-2026-000024: description alone ("Blinking at Main road") is unclear;
    the title names the problem, so the complaint must be classified and routed."""
    login(client, *CITIZEN)
    _, code = submit(client, "Traffic Signal Not working", "Blinking at Main road near the bus stand")
    c = _c(code)
    assert c.text_category.name == "Traffic Signal" and c.status == "Assigned"
    assert c.department.code == "TEC"
