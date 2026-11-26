"""JSON endpoints: AI prediction (text / image / multimodal) and dashboard stats.
Session-authenticated and CSRF-protected (X-CSRFToken header)."""
import os
import tempfile

from flask import Blueprint, current_app, jsonify, request
from flask_login import login_required

from .auth import role_required
from .services.analytics import stats
from .services.fusion import REVIEW_REASON_TEXT, fuse
from .services.uploads import UploadError, save_image

bp = Blueprint("api", __name__, url_prefix="/api")


def _ai():
    return current_app.extensions["ai_service"]


@bp.route("/ai/predict-text", methods=["POST"])
@login_required
def predict_text():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if len(text) < 5:
        return jsonify(error="Text is too short"), 400
    return jsonify(_ai().predict_text(text[:1000]))


def _temp_image():
    f = request.files.get("photo")
    if not f or not f.filename:
        return None
    cfg = dict(current_app.config)
    cfg["UPLOAD_FOLDER"] = current_app.config["UPLOAD_FOLDER"] / "tmp"
    name = save_image(f, cfg)
    return cfg["UPLOAD_FOLDER"] / name


@bp.route("/ai/predict-image", methods=["POST"])
@role_required("admin", "officer")
def predict_image():
    ai = _ai()
    if not ai.image:
        return jsonify(error="Image model is not available"), 503
    try:
        path = _temp_image()
    except UploadError as e:
        return jsonify(error=str(e)), 400
    if path is None:
        return jsonify(error="No photo uploaded"), 400
    try:
        return jsonify(ai.predict_image(str(path)))
    finally:
        os.remove(path)


@bp.route("/ai/classify", methods=["POST"])
@role_required("admin")
def classify():
    """Multimodal demo endpoint (does not create a complaint)."""
    ai = _ai()
    text = (request.form.get("text") or "").strip()
    if len(text) < 5:
        return jsonify(error="Text is too short"), 400
    try:
        path = _temp_image()
    except UploadError as e:
        return jsonify(error=str(e)), 400
    try:
        r = ai.classify(text[:1000], str(path) if path else None, in_area=True)
    finally:
        if path:
            os.remove(path)
    fr = r["fusion"]
    # also show what pure text-only would have decided, for comparison
    text_only = fuse(r["text"]["probs"], None, None, True, ai.fusion_cfg)
    return jsonify(text=r["text"], image=r["image"], image_error=r["image_error"], fusion=fr.to_dict(),
                   review_reason_text=REVIEW_REASON_TEXT.get(fr.reason), text_only=text_only.to_dict(),
                   config=ai.fusion_cfg, image_classes=ai.image_classes, ms=r["ms"])


@bp.route("/stats")
@role_required("admin")
def api_stats():
    return jsonify(stats())
