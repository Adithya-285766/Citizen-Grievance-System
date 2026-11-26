import io
import os
import re
import sys
from pathlib import Path

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import TestConfig  # noqa: E402


@pytest.fixture(scope="session")
def ai():
    """Real trained models, loaded once per test session."""
    from app.services.ai_service import AIService
    cfg = {k: getattr(TestConfig, k) for k in dir(TestConfig) if k.isupper()}
    return AIService(cfg)


@pytest.fixture()
def app(ai, tmp_path):
    from app import create_app
    from init_db import seed

    class Cfg(TestConfig):
        UPLOAD_FOLDER = tmp_path / "uploads"

    application = create_app(Cfg, load_ai=False)
    application.extensions["ai_service"] = ai
    seed(application)
    yield application
    from app.extensions import db
    with application.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def ctx(app):
    with app.app_context():
        yield app


def login(client, email, password):
    return client.post("/login", data={"email": email, "password": password}, follow_redirects=False)


def logout(client):
    return client.post("/logout")


CITIZEN = ("citizen@example.com", "Citizen@123")
CITIZEN2 = ("citizen2@example.com", "Citizen@123")
ADMIN = ("admin@cgms.example.com", "Admin@123")
OFFICER_RID = ("officer.rid@cgms.example.com", "Officer@123")
OFFICER_PES = ("officer.pes@cgms.example.com", "Officer@123")
OFFICER_TEC = ("officer.tec@cgms.example.com", "Officer@123")


def submit(client, title, description, lat=12.9716, lon=77.5946, photo=None, area=None):
    data = {"title": title, "description": description, "location_source": "AREA" if area else "GPS",
            "area_name": area or ""}
    if not area:
        data.update(latitude=str(lat), longitude=str(lon))
    if photo is not None:
        data["photo"] = photo
    r = client.post("/complaints/new", data=data, content_type="multipart/form-data", follow_redirects=False)
    m = re.search(r"/complaints/(CGR-\d{4}-\d{6})", r.headers.get("Location", ""))
    return r, (m.group(1) if m else None)


def image_file(path, name=None):
    return (io.BytesIO(Path(path).read_bytes()), name or Path(path).name)


def first_test_image(category_folder):
    d = ROOT / "dataset" / "images" / "processed" / "test" / category_folder
    files = sorted(d.glob("*.jpg")) if d.exists() else []
    return files[0] if files else None


def pick_test_image(ai, category_folder, predicted=None, wrong=False):
    """First held-out test image (sorted, deterministic) that passes the quality
    gate and whose REAL image-model prediction equals `predicted` (or differs
    from the folder label when wrong=True)."""
    d = ROOT / "dataset" / "images" / "processed" / "test" / category_folder
    label = "Road/Pothole" if category_folder == "Road_Pothole" else category_folder
    for f in sorted(d.glob("*.jpg")) if d.exists() else []:
        r = ai.predict_image(str(f))
        if r["quality"] != "OK":
            continue
        if wrong and r["category"] != label and r["confidence"] >= 0.7:
            return f, r
        if not wrong and r["category"] == (predicted or label):
            return f, r
    return None, None
