"""Public landing page and access-checked photo serving."""
from flask import Blueprint, abort, current_app, redirect, render_template, send_from_directory, url_for
from flask_login import current_user, login_required

from .access import can_view
from .auth import home_for
from .models import Complaint

bp = Blueprint("main", __name__)


@bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for(home_for(current_user)))
    return render_template("index.html")


@bp.route("/media/complaint/<code>")
@login_required
def complaint_photo(code):
    """Photos are stored outside /static and only served to users allowed to see
    the complaint; the internal file name/path is never exposed."""
    c = Complaint.query.filter_by(complaint_code=code).first()
    if c is None or not c.image_path or not can_view(current_user, c):
        abort(404)
    resp = send_from_directory(current_app.config["UPLOAD_FOLDER"], c.image_path)
    resp.headers["Cache-Control"] = "private, max-age=3600"
    return resp
