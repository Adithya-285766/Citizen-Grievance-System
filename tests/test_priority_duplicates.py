"""10-12: priority assignment, hazard overrides, duplicate detection."""
import pytest

from app.services.duplicates import haversine_m
from app.services.priority import assign_priority, find_phrase
from config import Config
from conftest import CITIZEN, CITIZEN2, login, logout, submit

U, H = Config.URGENCY_GROUPS, Config.HAZARD_RULES


def P(text, cat, base, dups=0):
    return assign_priority(text, cat, base, U, H, dups)


def test_base_priority():
    p, reason, rule = P("garbage near my house", "Garbage", "Low")
    assert p == "Low" and rule == "BASE" and "Base Low (Garbage)" in reason


def test_urgency_raises_one_level_but_not_above_high():
    assert P("garbage overflowing near the shop", "Garbage", "Low")[0] == "Medium"
    assert P("signal off near the school", "Traffic Signal", "High")[0] == "High"   # capped at High


@pytest.mark.parametrize("text,cat,base,expected", [
    # the user's real complaint: duration + traffic + health (with typo 'trafiic') -> 3 signals -> +2 levels
    ("There is Garbage Piled since 5 days near main road causing bad odour and trafiic congestion",
     "Garbage", "Low", "High"),
    ("garbage near my house", "Garbage", "Low", "Low"),
    ("Garbage bin overflowing near the market for a week", "Garbage", "Low", "Medium"),
    ("Dead animal lying with garbage on the road", "Garbage", "Low", "High"),              # H10
    ("The drain is blocked", "Drainage", "Medium", "Medium"),
    ("Drain overflowing, mosquitoes breeding and children falling sick", "Drainage", "Medium", "High"),
    ("Street light not working on our lane", "Streetlight", "Low", "Low"),
    ("Street lights not working at night", "Streetlight", "Low", "Medium"),
    ("Pitch dark road, chain snatching happened yesterday", "Streetlight", "Low", "High"),  # H9
    ("Small crack on the footpath", "Road/Pothole", "Medium", "Medium"),
    ("Huge pothole, bike rider fell", "Road/Pothole", "Medium", "High"),
    ("No water supply since 3 days", "Water Leakage/Supply", "Medium", "High"),
    ("Tree branch fell on the footpath", "Fallen Tree", "Medium", "Medium"),
    ("Tree fell on the power line", "Fallen Tree", "Medium", "Critical"),                  # H2
    ("Smoke coming from the transformer", "Electrical Hazard", "High", "Critical"),        # H8
    ("Stray dogs barking at night", "Other", "Low", "Medium"),
    ("Stray dogs biting children near the school, urgent", "Other", "Low", "Medium"),
])
def test_urgency_and_hazard_rules_per_category(text, cat, base, expected):
    assert P(text, cat, base)[0] == expected


def test_urgency_never_reaches_critical_without_hazard():
    p, reason, rule = P("urgent!! for 2 weeks garbage stinking near school causing traffic jam", "Garbage", "Low")
    assert p == "High" and rule == "URGENCY" and "urgency signal" in reason


def test_typo_tolerance():
    assert P("garbage causing trafiic congestion", "Garbage", "Low")[0] == "Medium"


def test_hazard_override_critical_for_any_category():
    p, reason, rule = P("there is a live wire hanging on the road", "Other", "Low")
    assert p == "Critical" and rule == "H1" and "H1" in reason


def test_hazard_rules_take_precedence_over_category():
    assert P("tree has fallen and is blocking the road", "Fallen Tree", "Medium")[:3:2] == ("High", "H3")
    assert P("a tree fell on the power line", "Fallen Tree", "Medium")[0] == "Critical"
    assert P("sewage mixing with drinking water", "Water Leakage/Supply", "Medium")[0] == "High"


def test_negated_hazard_is_ignored():
    assert not find_phrase("there is no live wire here", "live wire")
    assert P("no sparking seen, just a dim lamp", "Streetlight", "Low")[0] == "Low"


def test_community_impact():
    p, reason, rule = P("pothole on road", "Road/Pothole", "Medium", dups=3)
    assert p == "High" and rule == "COMMUNITY"


def test_haversine_known_distance():
    # 0.001 deg latitude ~ 111 m
    assert haversine_m(12.9716, 77.5946, 12.9726, 77.5946) == pytest.approx(111.2, abs=1.0)


def test_duplicate_flagged_for_nearby_similar_complaint(client, ctx):
    from app.models import Complaint, DuplicateFlag
    login(client, *CITIZEN)
    _, c1 = submit(client, "Pothole", "Very deep pothole on the main road near the bus stop, bikes are skidding.",
                   12.97160, 77.59460)
    logout(client)
    login(client, *CITIZEN2)
    _, c2 = submit(client, "Pothole again", "Deep pothole near the bus stop on the main road, scooters skidding.",
                   12.97170, 77.59465)          # ~12 m away
    _, c3 = submit(client, "Pothole far", "Very deep pothole on the main road near the bus stop, bikes are skidding.",
                   12.99000, 77.60000)          # ~2 km away
    n2 = Complaint.query.filter_by(complaint_code=c2).one()
    n3 = Complaint.query.filter_by(complaint_code=c3).one()
    flags = DuplicateFlag.query.filter_by(complaint_id=n2.complaint_id).all()
    assert len(flags) == 1 and flags[0].matched.complaint_code == c1
    assert flags[0].distance_m < 25 and flags[0].text_similarity > 0.3 and flags[0].flag_status == "PENDING"
    assert DuplicateFlag.query.filter_by(complaint_id=n3.complaint_id).count() == 0
    assert Complaint.query.count() == 3          # nothing deleted


def test_duplicate_not_flagged_for_different_category(client, ctx):
    from app.models import DuplicateFlag
    login(client, *CITIZEN)
    submit(client, "Pothole", "Very deep pothole on the main road near the bus stop, bikes are skidding.")
    submit(client, "Garbage", "Garbage dumped near the bus stop is overflowing and stinking badly for a week.")
    assert DuplicateFlag.query.count() == 0
