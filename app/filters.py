"""Jinja helpers: badges, date formatting, review-reason text."""
from datetime import datetime, timedelta

from .services.fusion import REVIEW_REASON_TEXT

STATUS_CLASS = {"Submitted": "secondary", "Under Verification": "warning", "Assigned": "info",
                "In Progress": "primary", "Resolved": "success", "Rejected": "dark"}
PRIORITY_CLASS = {"Critical": "danger", "High": "orange", "Medium": "warning", "Low": "success"}
MODE_TEXT = {"FUSED": "Text + image fusion", "TEXT_ONLY": "Text only (no photo)",
             "TEXT_ONLY_LOW_QUALITY": "Text only (photo low quality)",
             "TEXT_ONLY_IMAGE_NA": "Text only (category not in image model)",
             "TEXT_ONLY_IMAGE_ERROR": "Text only (image model error)"}


def register(app):
    @app.template_filter("dt")
    def dt(v, fmt="%d %b %Y, %H:%M"):
        return v.strftime(fmt) if v else "-"

    @app.template_filter("pct")
    def pct(v):
        return "-" if v is None else f"{v * 100:.1f}%"

    @app.template_filter("ago")
    def ago(v):
        if not v:
            return "-"
        s = (datetime.now() - v).total_seconds()
        future = s < 0
        s = abs(s)
        for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
            if s >= n:
                txt = f"{int(s // n)}{unit}"
                return f"in {txt}" if future else f"{txt} ago"
        return "just now"

    @app.template_filter("duration")
    def duration(seconds):
        """seconds -> '2d 4h' / '3h 20m' / '12m' (absolute value)."""
        if seconds is None:
            return "-"
        s = int(abs(seconds))
        d, h, m = s // 86400, (s % 86400) // 3600, (s % 3600) // 60
        if d:
            return f"{d}d {h}h"
        if h:
            return f"{h}h {m}m"
        return f"{max(m, 1)}m"

    def sla_window(c):
        """(earliest, latest) expected resolution time for the complaint's priority."""
        if not c.created_at or not c.priority:
            return None, None
        lo, hi = app.config["SLA_WINDOW_HOURS"].get(c.priority, (None, None))
        if hi is None:
            return None, c.due_at
        scale = max(app.config.get("SLA_TIME_SCALE", 1.0), 1e-9)
        return c.created_at + timedelta(hours=lo / scale), c.due_at

    def sla_label(priority):
        lo, hi = app.config["SLA_WINDOW_HOURS"].get(priority, (0, 0))
        if lo == hi:
            return f"{hi} hours" if hi < 48 else f"{hi // 24} days"
        return f"{lo // 24}-{hi // 24} days"

    def photo_ok(c):
        """True when the complaint's photo file still exists in the upload folder."""
        return bool(c.image_path) and (app.config["UPLOAD_FOLDER"] / c.image_path).is_file()

    @app.context_processor
    def helpers():
        return {"status_class": lambda s: STATUS_CLASS.get(s, "secondary"),
                "priority_class": lambda p: PRIORITY_CLASS.get(p, "secondary"),
                "reason_text": lambda r: REVIEW_REASON_TEXT.get(r, r or ""),
                "mode_text": lambda m: MODE_TEXT.get(m, m or "-"),
                "now": datetime.now, "sla_window": sla_window, "sla_label": sla_label,
                "photo_ok": photo_ok}
