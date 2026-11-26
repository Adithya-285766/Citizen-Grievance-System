"""Flask application factory.  Trained models are loaded once at start-up and
kept in memory (HLD 19.1); the SLA monitor runs on a background timer."""
import logging
import os

from flask import Flask, render_template

from .extensions import csrf, db, login_manager


def create_app(config_object=None, load_ai=True):
    from config import Config

    app = Flask(__name__, instance_relative_config=False)
    app.config.from_object(config_object or Config)
    app.json.sort_keys = False  # keep chronological / configured order in /api/stats
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    db.init_app(app)
    csrf.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message_category = "warning"
    login_manager.session_protection = "strong"

    from .models import User

    @login_manager.user_loader
    def load_user(uid):
        return db.session.get(User, int(uid))

    from .auth import bp as auth_bp
    from .routes_admin import bp as admin_bp
    from .routes_api import bp as api_bp
    from .routes_citizen import bp as citizen_bp
    from .routes_main import bp as main_bp
    from .routes_officer import bp as officer_bp
    for bp in (main_bp, auth_bp, citizen_bp, officer_bp, admin_bp, api_bp):
        app.register_blueprint(bp)

    from . import filters
    filters.register(app)

    @app.errorhandler(403)
    def forbidden(_e):
        return render_template("error.html", code=403, message="You do not have permission to view this page."), 403

    @app.errorhandler(404)
    def not_found(_e):
        return render_template("error.html", code=404, message="The page or record was not found."), 404

    @app.errorhandler(413)
    def too_large(_e):
        return render_template("error.html", code=413, message="The upload is too large (photo limit 5 MB)."), 413

    @app.errorhandler(500)
    def server_error(_e):
        db.session.rollback()
        return render_template("error.html", code=500, message="Something went wrong. Please try again."), 500

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        return resp

    with app.app_context():
        db.create_all()
        if load_ai:
            from .services.ai_service import AIService
            app.extensions["ai_service"] = AIService(app.config)

    # start the scheduler once (avoid the reloader's parent process)
    if app.config.get("SCHEDULER_ENABLED") and (not app.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true"):
        from .services.sla import start_scheduler
        app.extensions["scheduler"] = start_scheduler(app)
    return app
