"""M1 citizen interface: dashboard, complaint submission, tracking."""
from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user

from .access import get_complaint_or_404
from .auth import role_required
from .extensions import db
from .forms import ComplaintForm
from .models import Complaint, DuplicateFlag
from .services.analytics import totals
from .services.pipeline import submit_complaint
from .services.uploads import UploadError, save_image

bp = Blueprint("citizen", __name__)


@bp.route("/citizen/dashboard")
@role_required("citizen")
def dashboard():
    q = Complaint.query.filter_by(citizen_id=current_user.user_id)
    recent = q.order_by(Complaint.created_at.desc()).limit(6).all()
    return render_template("citizen/dashboard.html", t=totals(q), recent=recent)


@bp.route("/complaints/new", methods=["GET", "POST"])
@role_required("citizen")
def new_complaint():
    cfg = current_app.config
    form = ComplaintForm()
    form.area_name.choices = [("", "- select your area -")] + [(a, a) for a in cfg["AREAS"]]
    if form.validate_on_submit():
        src = form.location_source.data if form.location_source.data in ("GPS", "MAP", "AREA") else "GPS"
        lat, lon, area = form.latitude.data, form.longitude.data, None
        if src == "AREA" or lat is None or lon is None:
            area = form.area_name.data
            if area not in cfg["AREAS"]:
                form.area_name.errors.append("Allow location access or select your area.")
                return render_template("citizen/submit.html", form=form), 400
            lat, lon = cfg["AREAS"][area]
            src = "AREA"
        image_name = None
        photo = request.files.get("photo")
        if photo and photo.filename:
            try:
                image_name = save_image(photo, cfg)
            except UploadError as e:
                form.photo.errors.append(f"{e} You can submit without a photo.")
                return render_template("citizen/submit.html", form=form), 400
        description = " ".join(form.description.data.split())
        c = submit_complaint(current_user, title=form.title.data.strip(), description=description,
                             latitude=float(lat), longitude=float(lon), location_source=src, area_name=area,
                             address_text=(form.address_text.data or "").strip() or None, image_filename=image_name)
        flash(f"Complaint {c.complaint_code} submitted successfully.", "success")
        return redirect(url_for("citizen.track", code=c.complaint_code, new=1))
    return render_template("citizen/submit.html", form=form), (400 if form.is_submitted() else 200)


@bp.route("/complaints/mine")
@role_required("citizen")
def my_complaints():
    q = Complaint.query.filter_by(citizen_id=current_user.user_id)
    status = request.args.get("status", "")
    search = request.args.get("q", "").strip()
    if status:
        q = q.filter(Complaint.status == status)
    if search:
        like = f"%{search}%"
        q = q.filter((Complaint.complaint_code.ilike(like)) | (Complaint.title.ilike(like)))
    return render_template("citizen/list.html", complaints=q.order_by(Complaint.created_at.desc()).all(),
                           status=status, search=search)


@bp.route("/complaints/<code>")
@role_required("citizen")
def track(code):
    c = get_complaint_or_404(code, current_user)
    dup = DuplicateFlag.query.filter(DuplicateFlag.complaint_id == c.complaint_id,
                                     DuplicateFlag.flag_status != "DISMISSED").count()
    return render_template("citizen/track.html", c=c, dup_count=dup, new=request.args.get("new"),
                           image_classes=current_app.extensions["ai_service"].image_classes)


@bp.app_context_processor
def _db():
    return {"db": db}
