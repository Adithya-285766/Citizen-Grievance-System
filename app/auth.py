"""Registration (citizens only), login/logout and role-based access control."""
from functools import wraps
from urllib.parse import urlparse

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from .extensions import db
from .forms import LoginForm, RegisterForm
from .models import User

bp = Blueprint("auth", __name__)


def role_required(*roles):
    """@role_required("admin") - every staff route uses this decorator."""
    def deco(fn):
        @wraps(fn)
        @login_required
        def wrapper(*a, **kw):
            if current_user.role not in roles:
                abort(403)
            return fn(*a, **kw)
        return wrapper
    return deco


def home_for(user):
    return {"citizen": "citizen.dashboard", "officer": "officer.queue", "admin": "admin.dashboard"}[user.role]


@bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for(home_for(current_user)))
    form = RegisterForm()
    if form.validate_on_submit():
        email = form.email.data.strip().lower()
        if User.query.filter_by(email=email).first():
            form.email.errors.append("An account with this email already exists.")
        else:
            u = User(full_name=form.full_name.data.strip(), email=email, phone=form.phone.data.strip() or None,
                     role="citizen")  # role is never taken from the request
            u.set_password(form.password.data)
            db.session.add(u)
            db.session.commit()
            flash("Registration successful - please log in.", "success")
            return redirect(url_for("auth.login"))
    return render_template("auth/register.html", form=form)


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for(home_for(current_user)))
    form = LoginForm()
    if form.validate_on_submit():
        u = User.query.filter_by(email=form.email.data.strip().lower()).first()
        if u and u.is_active and u.check_password(form.password.data):
            login_user(u, remember=form.remember.data)
            nxt = request.args.get("next")
            if nxt and urlparse(nxt).netloc == "" and nxt.startswith("/"):
                return redirect(nxt)
            return redirect(url_for(home_for(u)))
        flash("Invalid email or password.", "danger")  # generic message
    return render_template("auth/login.html", form=form)


@bp.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("main.index"))
