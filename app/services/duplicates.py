"""M4 duplicate detector (design doc 23.8, Algorithm 4).

Three signals: TF-IDF cosine similarity (same feature space as the classifier),
Haversine distance and time window.  Flags are only suggestions for an officer;
no complaint is ever deleted or closed automatically.
"""
import math
from datetime import timedelta

from sqlalchemy import or_

from ..extensions import db
from ..models import Complaint, DuplicateFlag

EARTH_R = 6371000.0


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def bounding_box(lat, lon, radius_m):
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return lat - dlat, lat + dlat, lon - dlon, lon + dlon


def find_duplicates(complaint, category, text_model, near_m=25, theta=0.40, max_flags=3):
    """Create up to `max_flags` PENDING Duplicate_Flags rows for `complaint`.
    `category` is the Category row used for comparison (final or fused)."""
    if category is None:
        return []
    D = category.dup_radius_m
    window = timedelta(days=category.dup_window_days)
    since = complaint.created_at - window
    area_mode = complaint.location_source == "AREA"
    q = Complaint.query.filter(
        Complaint.complaint_id != complaint.complaint_id,
        Complaint.status != "Rejected",
        Complaint.created_at >= since,
        Complaint.created_at <= complaint.created_at,
        or_(Complaint.final_category_id == category.category_id,
            (Complaint.final_category_id.is_(None)) & (Complaint.fused_category_id == category.category_id)),
    )
    if not area_mode:
        la1, la2, lo1, lo2 = bounding_box(complaint.latitude, complaint.longitude, D)
        q = q.filter(or_(Complaint.location_source == "AREA",
                         Complaint.latitude.between(la1, la2) & Complaint.longitude.between(lo1, lo2)))
    cands = q.all()
    if not cands:
        return []
    sims = text_model.similarity(complaint.description, [c.description for c in cands])
    matches = []
    for e, s in zip(cands, sims):
        d = haversine_m(complaint.latitude, complaint.longitude, e.latitude, e.longitude)
        if area_mode or e.location_source == "AREA":   # distance unreliable for area selection
            ok = bool(complaint.area_name) and complaint.area_name == e.area_name and s >= theta
        else:
            ok = d <= D and (s >= theta or d <= near_m)
        if ok:
            score = 0.6 * float(s) + 0.4 * max(0.0, 1 - d / D)
            hours = abs((complaint.created_at - e.created_at).total_seconds()) / 3600
            matches.append((score, e, float(s), d, hours))
    matches.sort(key=lambda m: m[0], reverse=True)
    flags = []
    for score, e, s, d, hours in matches[:max_flags]:
        f = DuplicateFlag(complaint_id=complaint.complaint_id, matched_complaint_id=e.complaint_id,
                          text_similarity=round(s, 4), distance_m=round(d, 1), hours_apart=round(hours, 2),
                          dup_score=round(score, 4), flag_status="PENDING")
        db.session.add(f)
        flags.append(f)
    return flags


def open_duplicate_count(complaint):
    return DuplicateFlag.query.filter(DuplicateFlag.complaint_id == complaint.complaint_id,
                                      DuplicateFlag.flag_status != "DISMISSED").count()
