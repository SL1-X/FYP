from flask import Blueprint, render_template, request, redirect, url_for, session, flash
from app.utils.logger import get_logger
from app.services.user_service import user_service
from app.services.password_reset_service import password_reset_service

logger = get_logger(__name__)

bp = Blueprint("auth", __name__)


@bp.route("/")
def home():
    return render_template("home.html")


@bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        password_confirm = request.form.get("password_confirm", "")
        email = request.form.get("email", "").strip()
        if password != password_confirm:
            flash("Passwords do not match.", "error")
            return render_template("register.html")
        try:
            user_service.register(username, password, email)
            flash("Registration successful.", "success")
            return redirect(url_for("auth.home"))
        except ValueError as e:
            logger.error(f"RegisterFailed:{str(e)}")
            flash(str(e), "error")
        except Exception as e:
            logger.error(f"RegisterFailed:{str(e)}")
            flash("Registration failed.", "error")

    return render_template("register.html")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        # Login(,URL)
        next_url = request.form.get("next") or request.args.get("next")
        try:
            user = user_service.login(email, password)
            # sessionflask,
            # Login,UserID
            session["user_id"] = user["id"]
            # Settings,31
            session.permanent = True
            flash("Login successful.", "success")
            return redirect(next_url or url_for("auth.home"))
        except ValueError as e:
            logger.error(f"LoginFailed:{str(e)}")
            flash(str(e), "error")
        except Exception as e:
            logger.error(f"LoginFailed:{str(e)}")
            flash("Login failed.", "error")
    # GetorLogin failed.URLnext
    next_url = request.args.get("next")
    return render_template("login.html", next_url=next_url)


@bp.route("/logout")
def logout():
    # 
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("auth.home"))


@bp.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        try:
            password_reset_service.create_reset_request(email)
            flash("If the email is registered, a verification code has been sent.", "success")
            return redirect(url_for("auth.reset_password", email=email))
        except ValueError as e:
            logger.error(f"Forgot PasswordFailed:{str(e)}")
            flash(str(e), "error")
        except Exception as e:
            logger.error(f"Forgot PasswordFailed:{str(e)}")
            flash("Failed to submit password reset request.", "error")
    return render_template("forgot_password.html")


@bp.route("/reset-password", methods=["GET", "POST"])
def reset_password():
    if request.method == "GET":
        email = request.args.get("email", "").strip()
        return render_template("reset_password.html", email=email)

    email = request.form.get("email", "").strip()
    verification_code = request.form.get("verification_code", "").strip()
    password = request.form.get("password", "")
    password_confirm = request.form.get("password_confirm", "")
    if password != password_confirm:
        flash("Passwords do not match.", "error")
        return render_template("reset_password.html", email=email)
    try:
        password_reset_service.reset_password(email, verification_code, password)
        flash("Password reset successful. Please log in with your new password.", "success")
        return redirect(url_for("auth.login"))
    except ValueError as e:
        logger.error(f"Reset PasswordFailed:{str(e)}")
        flash(str(e), "error")
    except Exception as e:
        logger.error(f"Reset PasswordFailed:{str(e)}")
        flash("Password reset failed. Please try again.", "error")
    return render_template("reset_password.html", email=email)
