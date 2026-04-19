"""
auth.py  —  Authentication Blueprint
Routes : /signup  /signin  /  /forgot-password  /verify-otp  /reset-password  /signout
"""

import random, smtplib, string
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from functools import wraps

import bcrypt
from flask import (Blueprint, flash, redirect, render_template,
                   request, session, url_for)
from pymongo import MongoClient

from config import (MAIL_FROM, MAIL_PASSWORD, MAIL_PORT,
                    MAIL_SERVER, MAIL_USERNAME, MONGO_DB, MONGO_URI)

auth_bp = Blueprint("auth", __name__)

# ── DB collections ────────────────────────────────────────────────────────────
_db     = MongoClient(MONGO_URI)[MONGO_DB]
users   = _db["users"]
otp_col = _db["otp_tokens"]


# ── Helpers ───────────────────────────────────────────────────────────────────
def _hash_pwd(pwd: str) -> str:
    return bcrypt.hashpw(pwd.encode(), bcrypt.gensalt()).decode()

def _check_pwd(pwd: str, hashed: str) -> bool:
    return bcrypt.checkpw(pwd.encode(), hashed.encode())

def _gen_otp() -> str:
    return "".join(random.choices(string.digits, k=6))

def _send_otp(to_email: str, otp: str):
    msg           = MIMEMultipart("alternative")
    msg["Subject"]= "DASA — Password Reset OTP"
    msg["From"]   = MAIL_FROM
    msg["To"]     = to_email
    html = f"""
    <div style="font-family:monospace;background:#07090d;color:#e4ecf4;
                padding:48px;border-radius:16px;max-width:480px;margin:auto">
      <div style="color:#00ffa3;font-size:22px;font-weight:900;
                  letter-spacing:4px;margin-bottom:24px">⬡ DASA</div>
      <p style="color:#7a90a8;margin-bottom:24px">Your one-time password:</p>
      <div style="font-size:52px;font-weight:900;letter-spacing:14px;
                  color:#fff;background:#111520;padding:24px;border-radius:12px;
                  text-align:center;border:1px solid #1c2333">{otp}</div>
      <p style="color:#3d5068;margin-top:24px;font-size:13px">
        Valid for 10 minutes. Do not share this code.</p>
    </div>"""
    msg.attach(MIMEText(html, "html"))
    with smtplib.SMTP(MAIL_SERVER, MAIL_PORT) as s:
        s.starttls()
        s.login(MAIL_USERNAME, MAIL_PASSWORD)
        s.sendmail(MAIL_FROM, to_email, msg.as_string())


# ── login_required decorator ──────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to continue.", "warning")
            return redirect(url_for("auth.signin"))
        return f(*args, **kwargs)
    return decorated


# ══════════════════════════════════════════════════════════════════════════════
# SIGN UP
# ══════════════════════════════════════════════════════════════════════════════
@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("auth.html", mode="signup")

    name     = request.form.get("name", "").strip()
    email    = request.form.get("email", "").strip().lower()
    pwd      = request.form.get("password", "")
    pwd_conf = request.form.get("confirm_password", "")

    errors = []
    if len(name) < 2:
        errors.append("Full name must be at least 2 characters.")
    if "@" not in email or "." not in email.split("@")[-1]:
        errors.append("Enter a valid email address.")
    if len(pwd) < 8:
        errors.append("Password must be at least 8 characters.")
    if pwd != pwd_conf:
        errors.append("Passwords do not match.")
    if users.find_one({"email": email}):
        errors.append("Email already registered — please sign in.")

    if errors:
        return render_template("auth.html", mode="signup",
                               errors=errors, name=name, email=email)

    users.insert_one({
        "name":       name,
        "email":      email,
        "password":   _hash_pwd(pwd),
        "created_at": datetime.utcnow(),
    })
    flash("Account created! Please sign in.", "success")
    return redirect(url_for("auth.signin"))


# ══════════════════════════════════════════════════════════════════════════════
# SIGN IN
# ══════════════════════════════════════════════════════════════════════════════
@auth_bp.route("/signin",  methods=["GET", "POST"])
@auth_bp.route("/login",   methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("auth.html", mode="signin")

    email = request.form.get("email", "").strip().lower()
    pwd   = request.form.get("password", "")

    errors = []
    if not email:
        errors.append("Email is required.")
    if not pwd:
        errors.append("Password is required.")

    if not errors:
        user = users.find_one({"email": email})
        if not user or not _check_pwd(pwd, user["password"]):
            errors.append("Invalid email or password.")

    if errors:
        return render_template("auth.html", mode="signin",
                               errors=errors, email=email)

    session.permanent = True
    session["user_id"]    = str(user["_id"])
    session["user_name"]  = user["name"]
    session["user_email"] = user["email"]
    return redirect(url_for("dashboard"))


# ══════════════════════════════════════════════════════════════════════════════
# FORGOT PASSWORD → send OTP
# ══════════════════════════════════════════════════════════════════════════════
@auth_bp.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "GET":
        return render_template("auth.html", mode="forgot")

    email = request.form.get("email", "").strip().lower()
    errors = []
    if "@" not in email or "." not in email.split("@")[-1]:
        errors.append("Enter a valid email address.")
    if errors:
        return render_template("auth.html", mode="forgot", errors=errors)

    user = users.find_one({"email": email})
    if not user:
        # Don't reveal if email exists
        return render_template("auth.html", mode="verify_otp", email=email)

    otp = _gen_otp()
    otp_col.delete_many({"email": email})
    otp_col.insert_one({
        "email":      email,
        "otp":        otp,
        "expires_at": datetime.utcnow() + timedelta(minutes=10),
    })
    try:
        _send_otp(email, otp)
    except Exception as e:
        return render_template("auth.html", mode="forgot",
                               errors=[f"Could not send email: {e}"])

    return render_template("auth.html", mode="verify_otp", email=email)


# ══════════════════════════════════════════════════════════════════════════════
# VERIFY OTP
# ══════════════════════════════════════════════════════════════════════════════
@auth_bp.route("/verify-otp", methods=["POST"])
def verify_otp():
    email = request.form.get("email", "").strip().lower()
    otp   = request.form.get("otp", "").strip()

    record = otp_col.find_one({"email": email, "otp": otp})
    if not record or record["expires_at"] < datetime.utcnow():
        return render_template("auth.html", mode="verify_otp", email=email,
                               errors=["Invalid or expired OTP. Try again."])

    otp_col.delete_many({"email": email})
    session["reset_email"] = email
    return render_template("auth.html", mode="reset_password", email=email)


# ══════════════════════════════════════════════════════════════════════════════
# RESET PASSWORD
# ══════════════════════════════════════════════════════════════════════════════
@auth_bp.route("/reset-password", methods=["POST"])
def reset_password():
    email    = request.form.get("email", "").strip().lower()
    pwd      = request.form.get("password", "")
    pwd_conf = request.form.get("confirm_password", "")

    errors = []
    if len(pwd) < 8:
        errors.append("Password must be at least 8 characters.")
    if pwd != pwd_conf:
        errors.append("Passwords do not match.")
    if session.get("reset_email") != email:
        errors.append("Session expired. Please restart password reset.")

    if errors:
        return render_template("auth.html", mode="reset_password",
                               email=email, errors=errors)

    users.update_one({"email": email},
                     {"$set": {"password": _hash_pwd(pwd)}})
    session.pop("reset_email", None)
    flash("Password reset successfully! Please sign in.", "success")
    return redirect(url_for("auth.signin"))


# ══════════════════════════════════════════════════════════════════════════════
# SIGN OUT
# ══════════════════════════════════════════════════════════════════════════════
@auth_bp.route("/signout")
def signout():
    session.clear()
    flash("Signed out successfully.", "info")
    return redirect(url_for("landing"))