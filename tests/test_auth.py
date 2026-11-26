"""1-3: registration, login/logout, role-based access + record-level access."""
from conftest import ADMIN, CITIZEN, CITIZEN2, OFFICER_PES, OFFICER_RID, login, logout, submit


def test_registration_creates_citizen_with_hashed_password(client, ctx):
    from app.models import User
    r = client.post("/register", data={"full_name": "New Person", "email": "New@Example.com", "phone": "9876543210",
                                       "password": "secret123", "confirm": "secret123", "role": "admin"})
    assert r.status_code == 302
    u = User.query.filter_by(email="new@example.com").first()
    assert u is not None and u.role == "citizen"          # cannot self-register as admin
    assert u.password_hash != "secret123" and u.check_password("secret123")


def test_registration_validation(client, ctx):
    r = client.post("/register", data={"full_name": "X Y", "email": "citizen@example.com", "password": "secret123",
                                       "confirm": "secret123"})
    assert b"already exists" in r.data
    r = client.post("/register", data={"full_name": "X Y", "email": "a@example.com", "password": "short",
                                       "confirm": "short"})
    assert b"At least 8 characters" in r.data


def test_login_logout(client):
    r = login(client, *CITIZEN)
    assert r.status_code == 302 and "/citizen/dashboard" in r.headers["Location"]
    assert client.get("/citizen/dashboard").status_code == 200
    logout(client)
    r = client.get("/citizen/dashboard")
    assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_login_wrong_password_generic_message(client):
    r = login(client, CITIZEN[0], "wrong-password")
    assert r.status_code == 200 and b"Invalid email or password" in r.data


def test_role_based_access(client):
    assert client.get("/admin/dashboard").status_code == 302         # anonymous -> login
    login(client, *CITIZEN)
    assert client.get("/admin/dashboard").status_code == 403
    assert client.get("/officer/queue").status_code == 403
    logout(client)
    login(client, *OFFICER_RID)
    assert client.get("/officer/queue").status_code == 200
    assert client.get("/admin/dashboard").status_code == 403
    assert client.get("/complaints/new").status_code == 403
    logout(client)
    login(client, *ADMIN)
    assert client.get("/admin/dashboard").status_code == 200
    assert client.get("/api/stats").status_code == 200


def test_record_level_access(client):
    login(client, *CITIZEN)
    _, code = submit(client, "Pothole", "There is a deep pothole on the main road near the bus stop, bikes are falling.")
    assert code
    logout(client)
    login(client, *CITIZEN2)                                          # other citizen
    assert client.get(f"/complaints/{code}").status_code == 404
    logout(client)
    login(client, *OFFICER_PES)                                       # other department
    assert client.get(f"/officer/complaints/{code}").status_code == 403
    logout(client)
    login(client, *OFFICER_RID)                                       # owning department
    assert client.get(f"/officer/complaints/{code}").status_code == 200
