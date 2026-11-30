"""Fake News Detection System - Flask application (BCSP-165)."""
import os, secrets, functools, time, json, threading
from flask import Flask, render_template, request, redirect, url_for, session, flash, abort
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import db, ml

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=50 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("HTTPS", "0") == "1",
)
UPLOAD_PATH = os.path.join(ml.BASE, "data", "uploaded.csv")
os.makedirs(os.path.dirname(UPLOAD_PATH), exist_ok=True)
db.init_db()
training_lock = threading.Lock()


def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("is_admin"):
            abort(403)
        return view(*args, **kwargs)
    return wrapped


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(32)
    return session["csrf"]


@app.before_request
def check_csrf():
    if request.method == "POST" and request.form.get("csrf") != session.get("csrf"):
        abort(400, "Invalid CSRF token")


app.jinja_env.globals["csrf_token"] = csrf_token


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if len(username) < 3 or "@" not in email or len(password) < 6:
            flash("Username must be at least 3 characters, enter a valid email and use a password of at least 6 characters.")
            return render_template("register.html"), 400
        conn = db.get_db()
        try:
            conn.execute("INSERT INTO users(username,email,password_hash) VALUES(?,?,?)",
                         (username, email, generate_password_hash(password)))
            conn.commit()
        except Exception:
            flash("Username or email already exists.")
            return render_template("register.html"), 409
        finally:
            conn.close()
        flash("Registration successful. Please log in.")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        now = time.time()
        conn = db.get_db()
        attempt = conn.execute("SELECT * FROM login_attempts WHERE username=?", (username,)).fetchone()
        if attempt and attempt["locked_until"] > now:
            wait_seconds = int(attempt["locked_until"] - now)
            conn.close()
            flash(f"Too many failed attempts. Try again in about {max(1, (wait_seconds + 59)//60)} minute(s).")
            return render_template("login.html"), 429
        user = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            conn.execute("DELETE FROM login_attempts WHERE username=?", (username,))
            conn.commit()
            conn.close()
            session.clear()
            session.update(user_id=user["id"], username=user["username"], is_admin=bool(user["is_admin"]))
            return redirect(url_for("index"))
        # Count failures in a rolling five-minute window; lock for five minutes at attempt five.
        if attempt and now - attempt["window_started"] <= 300:
            count, started = attempt["failed_count"] + 1, attempt["window_started"]
        else:
            count, started = 1, now
        locked_until = now + 300 if count >= 5 else 0
        conn.execute("INSERT INTO login_attempts(username,failed_count,window_started,locked_until) VALUES(?,?,?,?) "
                     "ON CONFLICT(username) DO UPDATE SET failed_count=excluded.failed_count, "
                     "window_started=excluded.window_started, locked_until=excluded.locked_until",
                     (username, count, started, locked_until))
        conn.commit()
        conn.close()
        flash("Invalid username or password.")
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    result = None
    if request.method == "POST":
        news_text = request.form.get("news_text", "").strip()
        if not 20 <= len(news_text) <= 5000:
            flash("News text must contain between 20 and 5,000 characters.")
        elif not ml.clean_text(news_text):
            flash("Please enter valid English news text (at least one meaningful English word is required).")
        elif not ml.model_exists():
            flash("Model not trained yet. Ask the administrator to train it.")
        else:
            try:
                label, confidence = ml.predict(news_text)
                conn = db.get_db()
                cur = conn.execute("INSERT INTO news_checks(user_id,news_text) VALUES(?,?)",
                                   (session["user_id"], news_text))
                check_id = cur.lastrowid
                version = conn.execute("SELECT id FROM model_versions ORDER BY id DESC LIMIT 1").fetchone()
                conn.execute("INSERT INTO predictions(check_id,label,confidence,model_version_id) VALUES(?,?,?,?)",
                             (check_id, label, confidence, version["id"] if version else None))
                conn.commit()
                conn.close()
                result = {"label": label, "confidence": confidence, "check_id": check_id}
            except Exception as exc:
                app.logger.exception("Prediction failed")
                flash(f"Prediction could not be completed: {exc}")
    return render_template("index.html", result=result)


@app.route("/history")
@login_required
def history():
    conn = db.get_db()
    rows = conn.execute(
        "SELECT n.id,n.news_text,n.created_at,p.label,p.confidence,f.is_correct,f.comment "
        "FROM news_checks n JOIN predictions p ON p.check_id=n.id "
        "LEFT JOIN feedback f ON f.check_id=n.id AND f.user_id=n.user_id "
        "WHERE n.user_id=? ORDER BY n.id DESC", (session["user_id"],)).fetchall()
    conn.close()
    return render_template("history.html", rows=rows)


@app.route("/feedback/<int:check_id>", methods=["POST"])
@login_required
def feedback(check_id):
    conn = db.get_db()
    owner = conn.execute("SELECT user_id FROM news_checks WHERE id=?", (check_id,)).fetchone()
    if not owner or owner["user_id"] != session["user_id"]:
        conn.close()
        abort(403)
    correct = request.form.get("is_correct")
    if correct not in {"0", "1"}:
        conn.close()
        abort(400, "Invalid feedback value")
    conn.execute("INSERT INTO feedback(check_id,user_id,is_correct,comment) VALUES(?,?,?,?) "
                 "ON CONFLICT(check_id,user_id) DO UPDATE SET is_correct=excluded.is_correct, "
                 "comment=excluded.comment, created_at=CURRENT_TIMESTAMP",
                 (check_id, session["user_id"], int(correct), request.form.get("comment", "")[:300]))
    conn.commit()
    conn.close()
    flash("Thank you. Your feedback has been saved.")
    return redirect(url_for("history"))


@app.route("/admin", methods=["GET", "POST"])
@login_required
@admin_required
def admin():
    if request.method == "POST":
        uploaded = request.files.get("dataset")
        dataset_path = os.path.join(ml.BASE, "data", "sample.csv")
        if uploaded and uploaded.filename:
            if not secure_filename(uploaded.filename).lower().endswith(".csv"):
                flash("Only CSV files are allowed.")
                return redirect(url_for("admin"))
            uploaded.save(UPLOAD_PATH)
            dataset_path = UPLOAD_PATH
        if not training_lock.acquire(blocking=False):
            flash("A model training run is already in progress. Please try again later.")
            return redirect(url_for("admin"))
        try:
            metrics = ml.train(dataset_path)
            conn = db.get_db()
            conn.execute(
                "INSERT INTO model_versions(model_name,rows_used,accuracy,precision_s,recall_s,f1,confusion,comparison) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (metrics["model_name"], metrics["rows"], metrics["accuracy"], metrics["precision"],
                 metrics["recall"], metrics["f1"], json.dumps(metrics["confusion"]),
                 json.dumps(metrics["comparison"])))
            conn.commit()
            conn.close()
            flash(f"Training complete. Selected {metrics['model_name']} using validation F1 "
                  f"{metrics['validation_f1']:.3f}; test accuracy {metrics['accuracy']:.2%}.")
        except Exception as exc:
            app.logger.exception("Model training failed")
            flash(f"Training failed: {exc}")
        finally:
            training_lock.release()
        return redirect(url_for("admin"))

    conn = db.get_db()
    versions = conn.execute("SELECT * FROM model_versions ORDER BY id DESC").fetchall()
    stats = conn.execute(
        "SELECT (SELECT COUNT(*) FROM users WHERE is_admin=0) users, "
        "(SELECT COUNT(*) FROM news_checks) checks, "
        "(SELECT COUNT(*) FROM predictions WHERE label='FAKE') fake, "
        "(SELECT COUNT(*) FROM predictions WHERE label='REAL') real, "
        "(SELECT COUNT(*) FROM feedback) feedback_count, "
        "(SELECT COUNT(*) FROM feedback WHERE is_correct=0) wrong_feedback").fetchone()
    feedback_rows = conn.execute(
        "SELECT f.id,f.check_id,f.user_id,f.is_correct,f.comment,f.created_at,u.username,n.news_text,p.label "
        "FROM feedback f JOIN users u ON u.id=f.user_id "
        "JOIN news_checks n ON n.id=f.check_id JOIN predictions p ON p.check_id=f.check_id "
        "ORDER BY f.is_correct ASC,f.created_at DESC LIMIT 100").fetchall()
    conn.close()
    return render_template("admin.html", versions=versions, stats=stats, feedback_rows=feedback_rows)


@app.errorhandler(413)
def too_large(_error):
    flash("Uploaded CSV exceeds the 50 MB limit.")
    return redirect(url_for("admin"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
