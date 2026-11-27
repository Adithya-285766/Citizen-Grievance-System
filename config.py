"""Application configuration (design doc 18.1: thresholds, SLA hours, service
area and rules are configuration, not hard-coded logic).

All values marked "project-defined" are demonstration settings, NOT official
municipal standards.
"""
import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
INSTANCE_DIR.mkdir(exist_ok=True)


def _secret_key():
    env = os.environ.get("SECRET_KEY")
    if env:
        return env
    f = INSTANCE_DIR / "secret_key"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


class Config:
    SECRET_KEY = _secret_key()
    SQLALCHEMY_DATABASE_URI = os.environ.get("DATABASE_URL", f"sqlite:///{INSTANCE_DIR / 'grievance.db'}")
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # sessions / security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_HTTPONLY = True
    WTF_CSRF_TIME_LIMIT = None

    # uploads (stored OUTSIDE /static and served only through an access-checked route)
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    MAX_IMAGE_BYTES = 5 * 1024 * 1024                  # 5 MB photo limit (Table 7)
    MAX_CONTENT_LENGTH = 6 * 1024 * 1024               # whole request
    ALLOWED_IMAGE_EXT = {"jpg", "jpeg", "png"}
    ALLOWED_IMAGE_MIME = {"image/jpeg", "image/png"}

    # model artefacts
    MODEL_DIR = BASE_DIR / "models"
    TEXT_MODEL_PATH = MODEL_DIR / "text_model" / "text_model_v1.joblib"
    IMAGE_MODEL_PATH = MODEL_DIR / "image_model" / "cnn_mobilenetv2_v1.keras"
    IMAGE_LABELS_PATH = MODEL_DIR / "image_model" / "labels.json"
    IMAGE_QUALITY_PATH = MODEL_DIR / "image_model" / "quality.json"
    FUSION_CONFIG_PATH = MODEL_DIR / "fusion_config.json"
    LOAD_IMAGE_MODEL = True

    # complaint validation (Table 7)
    DESCRIPTION_MIN, DESCRIPTION_MAX = 15, 1000
    TITLE_MAX = 120

    # SLA - project-defined simulated deadlines (Table 17), in hours
    # target window shown to citizens (earliest, latest) in hours; the deadline is the latest value
    SLA_WINDOW_HOURS = {"Critical": (24, 24), "High": (72, 96), "Medium": (192, 240), "Low": (336, 360)}
    SLA_HOURS = {k: v[1] for k, v in SLA_WINDOW_HOURS.items()}  # deadline: 24 h / 4 d / 10 d / 15 d
    # demo mode: SLA_TIME_SCALE = 60 makes one SLA hour pass in one real minute
    SLA_TIME_SCALE = float(os.environ.get("SLA_TIME_SCALE", "1"))
    SLA_CHECK_MINUTES = 5
    SCHEDULER_ENABLED = True

    # service area: simplified polygon around Bengaluru (lat, lon) - jurisdiction check
    SERVICE_AREA_NAME = "Bengaluru (simulated service area)"
    SERVICE_AREA_POLYGON = [(13.18, 77.42), (13.18, 77.82), (12.78, 77.82), (12.78, 77.42)]
    # areas offered when GPS is refused (location_source = AREA); centroid coordinates
    AREAS = {
        "Jayanagar": (12.9250, 77.5938), "Koramangala": (12.9352, 77.6245), "Indiranagar": (12.9784, 77.6408),
        "Malleshwaram": (13.0031, 77.5643), "Basavanagudi": (12.9406, 77.5738), "Whitefield": (12.9698, 77.7500),
        "Hebbal": (13.0358, 77.5970), "Rajajinagar": (12.9910, 77.5520), "BTM Layout": (12.9166, 77.6101),
        "Electronic City": (12.8452, 77.6602), "Yelahanka": (13.1007, 77.5963), "Banashankari": (12.9255, 77.5468),
    }

    # duplicate detection (Table 14) - category-specific radius/window live in the Categories table
    DUP_NEAR_M = 25
    DUP_TEXT_THRESHOLD = 0.40
    DUP_MAX_FLAGS = 3

    # priority engine (Section 23.7) - initial configurable rules
    PRIORITY_LEVELS = ["Low", "Medium", "High", "Critical"]
    # Urgency signals, grouped by KIND.  Each matched group is one signal:
    #   1-2 distinct groups -> +1 level, >= 3 groups -> +2 levels (never above High).
    # Entries starting with "re:" are regular expressions; others are whole-word phrases.
    _NUM = r"(?:\d+|a|one|two|three|four|five|six|seven|eight|nine|ten|few|many|several|more than \w+)"
    URGENCY_GROUPS = {
        "duration": [rf"re:\b(?:since|for|from|past|last|over|almost)\s+{_NUM}\s+(?:days?|weeks?|months?)\b",
                     rf"re:\b{_NUM}\s+(?:days?|weeks?|months?)\s+(?:now|already|back)\b",
                     "for a week", "for weeks", "for months", "many days", "long time", "since long",
                     "not cleared", "not collected", "no action", "still not", "again and again", "repeatedly",
                     "complained many times", "earlier complaint", "ignored"],
        "traffic": ["traffic congestion", "traffic jam", "congestion", "traffic chaos", "traffic block",
                    "vehicles stuck", "vehicles cannot pass", "ambulance", "main road", "highway", "junction"],
        "health": ["odour", "odor", "smell", "smelling", "stink", "stinking", "foul", "mosquito", "mosquitoes",
                   "dengue", "malaria", "disease", "diseases", "infection", "sick", "health hazard", "unhygienic",
                   "rats", "flies", "breeding", "dead animal"],
        "vulnerable": ["children", "kids", "school", "hospital", "elderly", "senior citizens", "old people",
                       "pregnant", "disabled", "patients", "students"],
        "safety": ["accident", "accidents", "fell down", "rider fell", "bike fell", "people fell", "person fell",
                   "someone fell", "slipped", "skidding", "skidded", "dangerous", "risky",
                   "unsafe", "pitch dark", "night", "chain snatching", "robbery", "theft", "women"],
        "blockage": ["overflowing", "blocking", "flooded", "flooding", "water logging",
                     "waterlogging", "no water", "entering houses"],
        "explicit": ["urgent", "urgently", "emergency", "immediately", "asap", "at the earliest", "serious"],
    }
    URGENCY_PHRASES = [p for g in URGENCY_GROUPS.values() for p in g]  # flat list (backwards compatible)

    # Hazard overrides: set High / Critical directly; highest matching rule wins.
    HAZARD_RULES = [
        {"id": "H1", "category": "ANY", "result": "Critical",
         "phrases": ["live wire", "livewire", "exposed wire", "bare wire", "naked wire", "electric shock",
                     "got a shock", "sparking", "sparks", "electrocuted", "electrocution", "current leakage",
                     "current passing", "high tension wire"]},
        {"id": "H2", "category": "Fallen Tree", "result": "Critical",
         "phrases": ["on wire", "on the wire", "on wires", "on power line", "on the power line", "on electric wires",
                     "on vehicle", "on a vehicle", "on a car", "on the car", "on house", "on the house", "on a house",
                     "on people", "injured", "trapped"]},
        {"id": "H3", "category": "Fallen Tree", "result": "High",
         "phrases": ["blocking road", "blocking the road", "road blocked", "road is blocked", "fully blocked",
                     "fallen across", "lying across", "cannot pass", "about to fall", "may fall",
                     "leaning dangerously", "hanging dangerously"]},
        {"id": "H4", "category": "Traffic Signal", "result": "High",
         "phrases": ["not working", "all signals off", "signals off", "signal off", "blinking", "dead", "off since",
                     "malfunctioning", "green on both", "both sides green", "stuck on red", "stuck on green"]},
        {"id": "H5", "category": ["Drainage", "Water Leakage/Supply"], "result": "High",
         "phrases": ["sewage mixing", "contaminated", "dirty drinking water", "flooding homes", "entering houses",
                     "into houses", "smells like sewage", "sewage water in taps", "pipe burst", "burst",
                     "open manhole", "open drain", "no drinking water"]},
        {"id": "H6", "category": "Road/Pothole", "result": "High",
         "phrases": ["accident", "accidents", "sinkhole", "road caved in", "caved in", "open manhole",
                     "huge pothole", "deep pothole", "huge crater", "fell", "skidded"]},
        {"id": "H7", "category": "ANY", "result": "High",
         "phrases": ["fire", "collapsed", "injured", "explode", "explosion", "gas leak", "hospitalised",
                     "hospitalized", "bleeding"]},
        {"id": "H8", "category": "Electrical Hazard", "result": "Critical",
         "phrases": ["transformer fire", "transformer caught fire", "smoke", "burning smell", "blast", "short circuit",
                     "wire snapped", "wire fell", "pole fell", "pole about to fall", "touching the ground"]},
        {"id": "H9", "category": "Streetlight", "result": "High",
         "phrases": ["accident", "chain snatching", "robbery", "theft", "women feel unsafe", "unsafe for women",
                     "entire road dark", "whole street is dark", "pitch dark"]},
        {"id": "H10", "category": "Garbage", "result": "High",
         "phrases": ["dead animal", "carcass", "medical waste", "biomedical waste", "burning garbage",
                     "garbage burning", "dengue", "disease outbreak"]},
    ]


class TestConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    WTF_CSRF_ENABLED = False
    SCHEDULER_ENABLED = False
    LOAD_IMAGE_MODEL = True
