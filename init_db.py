"""Create the SQLite database and seed simulated departments, categories and
DEMONSTRATION-ONLY accounts.

    python init_db.py            # create tables + seed (keeps existing data)
    python init_db.py --reset    # delete the database file first
    python init_db.py --demo     # also submit sample complaints through the REAL AI pipeline
    python init_db.py --reprioritize   # re-score open complaints after changing priority rules

Departments are simulated and do not represent any real municipal body.
"""
import json
import os
import sys
from datetime import timedelta

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from config import INSTANCE_DIR, Config  # noqa: E402

DEPARTMENTS = [  # design doc Table 15
    ("Roads & Infrastructure Department", "RID", "Roads, potholes, footpaths"),
    ("Solid Waste Management Department", "SWM", "Garbage collection and black spots"),
    ("Storm-Water Drainage Department", "SWD", "Drains, sewage overflow, water-logging"),
    ("Water Supply Department", "WSD", "Pipeline leaks and supply"),
    ("Street Lighting Department", "SLD", "Streetlights"),
    ("Horticulture & Tree Cell", "HTC", "Fallen and dangerous trees"),
    ("Power & Electrical Safety Department", "PES", "Electrical hazards"),
    ("Traffic Engineering Cell", "TEC", "Traffic signals"),
    ("General Grievance Cell", "GGC", "Admin triage for 'Other' complaints"),
]
CATEGORIES = [  # name, dept code, base priority (Table 12), dup radius m (Table 14)
    ("Road/Pothole", "RID", "Medium", 100), ("Garbage", "SWM", "Low", 100),
    ("Drainage", "SWD", "Medium", 200), ("Water Leakage/Supply", "WSD", "Medium", 200),
    ("Streetlight", "SLD", "Low", 100), ("Fallen Tree", "HTC", "Medium", 100),
    ("Electrical Hazard", "PES", "High", 100), ("Traffic Signal", "TEC", "High", 100),
    ("Other", "GGC", "Low", 100),
]
DEMO_PASSWORDS = {"admin": "Admin@123", "citizen": "Citizen@123", "officer": "Officer@123"}
OFFICERS = [  # (name, dept code)
    ("Ravi Kumar", "RID"), ("Meena Rao", "RID"), ("Suresh Gowda", "SWM"), ("Lakshmi N", "SWD"),
    ("Arjun Shetty", "WSD"), ("Divya Prakash", "SLD"), ("Kiran Hegde", "HTC"), ("Farhan Ali", "PES"),
    ("Pooja Iyer", "TEC"), ("Naveen Murthy", "GGC"),
]

DEMO_COMPLAINTS = [  # (title, text, area, d_lat, d_lon, image file or None)  -- demo data
    ("Deep pothole near bus stop", "There is a very deep pothole near the bus stop on 9th main, two bikes skidded yesterday evening.", "Jayanagar", 0.0002, 0.0001, None),
    ("Pothole again near bus stop", "Huge pit on 9th main road near the bus stop, my scooter almost fell. Please repair the road.", "Jayanagar", 0.0003, 0.0002, None),
    ("Garbage not collected", "Garbage has not been collected for a week near the market, the bin is overflowing and stinking.", "Malleshwaram", 0, 0, None),
    ("Live wire hanging", "A live wire is hanging from the electric pole near the school gate, children pass here every day.", "Indiranagar", 0, 0, None),
    ("Drain overflowing", "The storm water drain is blocked and sewage water is entering houses on 3rd cross.", "BTM Layout", 0, 0, None),
    ("Pipe burst", "Drinking water pipeline burst on the main road, lots of clean water wasted since morning.", "Koramangala", 0, 0, None),
    ("Street lights off", "All the street lights on our road are not working, it is pitch dark after 7 pm.", "Basavanagudi", 0, 0, None),
    ("Tree blocking road", "A big tree fell during last night's rain and is blocking the road completely.", "Rajajinagar", 0, 0, None),
    ("Signal not working", "The traffic signal at the Hebbal junction is not working since morning, total chaos.", "Hebbal", 0, 0, None),
    ("Stray dogs", "Stray dogs are chasing people in our lane at night.", "Whitefield", 0, 0, None),
    ("Please check", "Something is wrong on our street near the park, please send someone to check.", "Yelahanka", 0, 0, None),
]


def seed(app, demo=False):
    from app.extensions import db
    from app.models import Category, Department, User

    with app.app_context():
        db.create_all()
        depts = {}
        for name, code, desc in DEPARTMENTS:
            d = Department.query.filter_by(code=code).first()
            if not d:
                d = Department(name=name, code=code, description=desc,
                               contact_email=f"{code.lower()}@cgms.example.com")
                db.session.add(d)
            depts[code] = d
        db.session.flush()

        image_classes = set()
        lp = Config.IMAGE_LABELS_PATH
        if lp.exists():
            image_classes = set(json.loads(lp.read_text())["labels"])
        for name, code, base, radius in CATEGORIES:
            c = Category.query.filter_by(name=name).first()
            if not c:
                c = Category(name=name, department_id=depts[code].department_id, base_priority=base,
                             dup_radius_m=radius, dup_window_days=7)
                db.session.add(c)
            c.image_supported = name in image_classes

        def user(email, name, role, dept=None, phone=None):
            u = User.query.filter_by(email=email).first()
            if not u:
                u = User(email=email, full_name=name, role=role, phone=phone,
                         department_id=depts[dept].department_id if dept else None)
                u.set_password(DEMO_PASSWORDS[role])
                db.session.add(u)
            return u

        user("admin@cgms.example.com", "Demo Admin", "admin")
        user("citizen@example.com", "Demo Citizen", "citizen", phone="9000000001")
        user("citizen2@example.com", "Second Citizen", "citizen", phone="9000000002")
        for i, (name, code) in enumerate(OFFICERS):
            suffix = "" if i == 0 or OFFICERS[i - 1][1] != code else "2"
            user(f"officer.{code.lower()}{suffix}@cgms.example.com", name, "officer", code)
        db.session.commit()
        print(f"Seeded {Department.query.count()} departments, {Category.query.count()} categories, "
              f"{User.query.count()} users. Image-supported categories: {sorted(image_classes) or 'none'}")

        if demo:
            seed_demo_complaints(app)


def seed_demo_complaints(app):
    """Runs the REAL pipeline (models, fusion, priority, duplicates, routing).
    Rows are titled with [DEMO] so they are never mistaken for real reports."""
    from app.extensions import db
    from app.models import Complaint, User
    from app.services.pipeline import submit_complaint

    cits = User.query.filter_by(role="citizen").order_by(User.user_id).all()
    for i, (title, text, area, dlat, dlon, _img) in enumerate(DEMO_COMPLAINTS):
        lat, lon = Config.AREAS[area]
        c = submit_complaint(cits[i % len(cits)], title=f"[DEMO] {title}", description=text,
                             latitude=lat + dlat, longitude=lon + dlon, location_source="GPS", area_name=None,
                             address_text=f"{area} (demo)")
        print(f"  {c.complaint_code}: {c.fused_category.name if c.fused_category else '-'} "
              f"({c.fused_confidence:.2f}) {c.status} {c.priority} {c.review_reason or ''}")
    # backdate one routed complaint so the SLA monitor has something overdue to show
    c = Complaint.query.filter(Complaint.status == "Assigned").order_by(Complaint.complaint_id).first()
    if c:
        c.created_at -= timedelta(days=20)
        c.due_at -= timedelta(days=20)
        db.session.commit()
        print(f"  backdated {c.complaint_code} by 20 days (demo of SLA escalation)")


if __name__ == "__main__":
    db_file = INSTANCE_DIR / "grievance.db"
    if "--reset" in sys.argv and db_file.exists():
        db_file.unlink()
        print("Deleted", db_file)
    from app import create_app
    if "--reprioritize" in sys.argv:   # re-score open complaints with the current priority rules
        application = create_app(load_ai=False)
        with application.app_context():
            from app.services.pipeline import reprioritize_open_complaints
            rows = reprioritize_open_complaints()
        for code, old, new in rows:
            print(f"  {code}: {old} -> {new}")
        print(f"Re-prioritised {len(rows)} open complaint(s).")
        sys.exit(0)
    demo = "--demo" in sys.argv
    application = create_app(load_ai=demo)
    seed(application, demo=demo)
    print("Database ready:", db_file)
    print("Demo-only logins:  admin@cgms.example.com / Admin@123 | citizen@example.com / Citizen@123 | "
          "officer.rid@cgms.example.com / Officer@123")
