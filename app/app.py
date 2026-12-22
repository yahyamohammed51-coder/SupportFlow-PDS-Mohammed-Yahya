"""SupportFlow Flask dashboard and REST endpoints with role-enforced data isolation."""

from datetime import timedelta
from functools import wraps
from io import BytesIO, StringIO
from pathlib import Path
import csv
import json
import os
import secrets
import uuid
import joblib
import pandas as pd
from flask import (
    Flask,
    abort,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
    Response,
    jsonify,
    send_file,
)
from dotenv import load_dotenv
from werkzeug.security import check_password_hash, generate_password_hash
from reportlab.pdfgen import canvas
from src.utils.config import ROOT, settings
from src.data.ingestion import normalize, validate
from src.models.training import score_text
from app.db import connect, initialize, audit
from app.agents import workflow, send_daily, ROLES

load_dotenv(ROOT / ".env")


def create_app(test_config=None):
    """Create an isolated app; require a secret in non-test usage."""
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("APP_SECRET"),
        DATABASE=os.environ.get("DB_PATH", str(ROOT / "runtime/supportflow.db")),
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,
        PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("HTTPS_ONLY") == "1",
    )
    if test_config:
        app.config.update(test_config)
    if not app.secret_key:
        raise RuntimeError("APP_SECRET is required. Follow INSTALL.md.")
    initialize(app.config["DATABASE"])

    def db():
        return connect(app.config["DATABASE"])

    @app.before_request
    def load_user():
        g.user = None
        if session.get("uid"):
            with db() as c:
                g.user = c.execute(
                    "SELECT id,username,role,enabled FROM users WHERE id=? AND enabled=1", (session["uid"],)
                ).fetchone()
            if not g.user:
                session.clear()
        if request.method in ("POST", "PUT", "DELETE"):
            token = request.form.get("csrf") or request.headers.get("X-CSRF-Token")
            if not token or not secrets.compare_digest(token, session.get("csrf", "")):
                abort(400, description="Invalid CSRF token")

    @app.context_processor
    def inject():
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        return {"csrf": session["csrf"], "roles": ROLES}

    def required(admin=False):
        def dec(func):
            @wraps(func)
            def wrapper(*a, **kw):
                if not g.user:
                    return redirect(url_for("login"))
                if admin and g.user["role"] != "admin":
                    abort(403)
                return func(*a, **kw)

            return wrapper

        return dec

    def scope():
        return ("", []) if g.user["role"] == "admin" else (" WHERE owner=?", [g.user["id"]])

    def active(c):
        row = c.execute("SELECT * FROM models WHERE active=1").fetchone()
        if not row:
            raise ValueError("No active trained model")
        p = (ROOT / row["path"]).resolve()
        if not p.is_relative_to(ROOT):
            raise ValueError("Invalid model path")
        return row, joblib.load(p)

    def classify(c, text, model=None):
        text = normalize(text)
        if not 2 <= len(text) <= 2000:
            raise ValueError("Ticket must contain 2–2000 characters")
        row, pipe = model or active(c)
        r = score_text(pipe, text, settings()["confidence_threshold"])
        # Store only normalized, identifier-redacted text; user warned to omit private data.
        pid = c.execute(
            "INSERT INTO predictions(owner,model_id,text,category,confidence,review,explanation) VALUES(?,?,?,?,?,?,?)",
            (g.user["id"], row["id"], text, r["category"], r["confidence"], int(r["review"]), json.dumps(r)),
        ).lastrowid
        workflow(c, pid, r)
        audit(c, g.user["id"], "prediction", f"Prediction {pid}; model {row['id']}")
        return r | {"id": pid, "text": text}

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            with db() as c:
                user = c.execute(
                    "SELECT * FROM users WHERE username=? AND enabled=1", (request.form.get("username", ""),)
                ).fetchone()
                if user and check_password_hash(user["password_hash"], request.form.get("password", "")):
                    session.clear()
                    session["uid"] = user["id"]
                    session.permanent = True
                    audit(c, user["id"], "login")
                    return redirect(url_for("home"))
                audit(c, None, "failed login")
                flash("Invalid username or password", "error")
        return render_template("login.html")

    @app.post("/logout")
    @required()
    def logout():
        with db() as c:
            audit(c, g.user["id"], "logout")
        session.clear()
        return redirect(url_for("login"))

    @app.route("/")
    @required()
    def home():
        where, args = scope()
        with db() as c:
            counts = dict(
                c.execute(
                    "SELECT COUNT(*) total, COALESCE(SUM(review),0) reviews, COALESCE(AVG(confidence),0) confidence FROM predictions"
                    + where,
                    args,
                ).fetchone()
            )
            model = c.execute("SELECT * FROM models WHERE active=1").fetchone()
            rows = c.execute("SELECT * FROM predictions" + where + " ORDER BY id DESC LIMIT 6", args).fetchall()
        m = json.loads(model["metrics"]) if model else {}
        return render_template("page.html", page="Overview", counts=counts, m=m, rows=rows)

    @app.route("/predict", methods=["GET", "POST"])
    @required()
    def predict():
        results = []
        if request.method == "POST":
            try:
                with db() as c:
                    results = [classify(c, request.form.get("text", ""))]
            except ValueError as e:
                flash(str(e), "error")
        return render_template("page.html", page="Prediction", results=results)

    @app.post("/predict/batch")
    @required()
    def batch():
        try:
            f = request.files["file"]
            d = pd.read_csv(f.stream)
            if "text" not in d.columns or not 1 <= len(d) <= 500 or d.text.isna().any():
                raise ValueError("CSV needs text column and 1–500 nonempty rows")
            if not d.text.map(lambda x: 2 <= len(normalize(x)) <= 2000).all():
                raise ValueError("Every text must contain 2–2000 characters")
            with db() as c:
                model = active(c)
                results = [classify(c, x, model) for x in d.text]
            return render_template("page.html", page="Prediction", results=results)
        except (ValueError, KeyError, pd.errors.ParserError) as e:
            flash(str(e), "error")
            return redirect(url_for("predict"))

    @app.post("/api/predict")
    @required()
    def api_predict():
        try:
            d = request.get_json()
            text = d.get("text", "") if isinstance(d, dict) else ""
            with db() as c:
                return jsonify(classify(c, text))
        except (ValueError, TypeError) as e:
            return jsonify(error=str(e)), 400

    @app.route("/history")
    @required()
    def history():
        with db() as c:
            where, args = scope()
            rows = c.execute("SELECT * FROM predictions" + where + " ORDER BY id DESC LIMIT 500", args).fetchall()
        return render_template("page.html", page="History", rows=rows)

    @app.route("/agents")
    @required()
    def agents():
        with db() as c:
            q = "SELECT a.* FROM agent_logs a JOIN predictions p ON p.id=a.prediction_id"
            args = []
            if g.user["role"] != "admin":
                q += " WHERE p.owner=?"
                args = [g.user["id"]]
            rows = c.execute(q + " ORDER BY a.id DESC LIMIT 200", args).fetchall()
        return render_template("page.html", page="Agent History", rows=rows)

    @app.route("/datasets", methods=["GET", "POST"])
    @required()
    def datasets():
        if request.method == "POST":
            try:
                f = request.files["file"]
                d = pd.read_excel(f.stream) if f.filename.lower().endswith(".xlsx") else pd.read_csv(f.stream)
                clean, report = validate(d)
                if not len(clean):
                    raise ValueError("No valid data after validation")
                folder = ROOT / "runtime/uploads"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / (uuid.uuid4().hex + ".csv")
                clean.to_csv(path, index=False)
                with db() as c:
                    c.execute(
                        "INSERT INTO datasets(owner,name,path,rows,status) VALUES(?,?,?,?,?)",
                        (
                            g.user["id"],
                            Path(f.filename).name,
                            str(path.relative_to(ROOT)),
                            len(clean),
                            "Pending approval",
                        ),
                    )
                    audit(c, g.user["id"], "dataset upload", json.dumps(report))
                flash("Validation report: " + json.dumps(report))
            except (ValueError, KeyError, pd.errors.ParserError) as e:
                flash(str(e), "error")
        with db() as c:
            q = "SELECT * FROM datasets"
            args = []
            if g.user["role"] != "admin":
                q += " WHERE owner=? OR owner IS NULL"
                args = [g.user["id"]]
            rows = c.execute(q, args).fetchall()
        return render_template("page.html", page="Datasets", rows=rows)

    @app.post("/datasets/<int:did>/<action>")
    @required(True)
    def dataset_action(did, action):
        with db() as c:
            if action == "approve":
                c.execute("UPDATE datasets SET status='Approved' WHERE id=? AND owner IS NOT NULL", (did,))
            elif action == "delete":
                row = c.execute("SELECT * FROM datasets WHERE id=? AND owner IS NOT NULL", (did,)).fetchone()
                if row and not c.execute("SELECT 1 FROM models WHERE dataset_id=?", (did,)).fetchone():
                    p = ROOT / row["path"]
                    p.unlink(missing_ok=True)
                    c.execute("DELETE FROM datasets WHERE id=?", (did,))
            else:
                abort(400)
            audit(c, g.user["id"], "dataset " + action, did)
        return redirect(url_for("datasets"))

    @app.route("/insights")
    @required()
    def insights():
        with db() as c:
            row = c.execute("SELECT * FROM models WHERE active=1").fetchone()
        m = json.loads(row["metrics"]) if row else {}
        return render_template(
            "page.html",
            page="EDA and Insights",
            m=m,
            charts=["class_counts", "lengths", "histogram", "comparison", "confusion", "importance"],
        )

    @app.route("/chart/<name>")
    @required()
    def chart(name):
        if name not in ["class_counts", "lengths", "histogram", "comparison", "confusion", "importance"]:
            abort(404)
        return send_file(ROOT / "models/charts" / f"{name}.png")

    @app.route("/models")
    @required(True)
    def models():
        with db() as c:
            rows = c.execute("SELECT * FROM models ORDER BY id DESC").fetchall()
        return render_template("page.html", page="Models", rows=rows)

    @app.post("/models/retrain")
    @required(True)
    def retrain():
        # Long job is synchronous in this academic local prototype. Preserve active model until explicit activation.
        from src.pipeline import run

        name = "version-" + uuid.uuid4().hex[:8]
        dest = ROOT / "models" / name
        result = run(dest)
        with db() as c:
            c.execute(
                "INSERT INTO models(name,path,metrics,active,dataset_id) VALUES(?,?,?,?,1)",
                (name, str((dest / "model.joblib").relative_to(ROOT)), json.dumps(result), 0),
            )
            audit(c, g.user["id"], "model retrained", name)
        flash("Benchmark retrained; review metrics before activation.")
        return redirect(url_for("models"))

    @app.post("/models/<int:mid>/activate")
    @required(True)
    def activate(mid):
        with db() as c:
            if not c.execute("SELECT 1 FROM models WHERE id=?", (mid,)).fetchone():
                abort(404)
            c.execute("UPDATE models SET active=0")
            c.execute("UPDATE models SET active=1 WHERE id=?", (mid,))
            audit(c, g.user["id"], "model activated", mid)
        return redirect(url_for("models"))

    @app.route("/users", methods=["GET", "POST"])
    @required(True)
    def users():
        with db() as c:
            if request.method == "POST":
                name = request.form.get("username", "").strip()
                pw = request.form.get("password", "")
                role = request.form.get("role", "")
                if not name or len(pw) < 12 or role not in ("admin", "analyst"):
                    flash("Username, 12-character password, and valid role required", "error")
                elif c.execute("SELECT 1 FROM users WHERE username=?", (name,)).fetchone():
                    flash("Username already exists", "error")
                else:
                    c.execute(
                        "INSERT INTO users(username,password_hash,role) VALUES(?,?,?)",
                        (name, generate_password_hash(pw), role),
                    )
                    audit(c, g.user["id"], "user added", name)
            rows = c.execute("SELECT id,username,role,enabled FROM users").fetchall()
        return render_template("page.html", page="Users", rows=rows)

    @app.post("/users/<int:uid>/toggle")
    @required(True)
    def toggle(uid):
        if uid == g.user["id"]:
            abort(400)
        with db() as c:
            c.execute("UPDATE users SET enabled=1-enabled WHERE id=?", (uid,))
            audit(c, g.user["id"], "user toggled", uid)
        return redirect(url_for("users"))

    @app.route("/audit")
    @required(True)
    def logs():
        with db() as c:
            rows = c.execute("SELECT * FROM audit ORDER BY id DESC LIMIT 500").fetchall()
        return render_template("page.html", page="Audit Log", rows=rows)

    @app.route("/reports/<fmt>")
    @required()
    def reports(fmt):
        with db() as c:
            where, args = scope()
            rows = c.execute("SELECT id,category,confidence,review,created FROM predictions" + where, args).fetchall()
            audit(c, g.user["id"], "report export", fmt)
        if fmt == "csv":
            f = StringIO()
            w = csv.writer(f)
            w.writerow(["id", "category", "confidence", "review", "created"])
            w.writerows([tuple(r) for r in rows])
            return Response(
                f.getvalue(),
                mimetype="text/csv",
                headers={"Content-Disposition": "attachment; filename=predictions.csv"},
            )
        if fmt == "pdf":
            f = BytesIO()
            p = canvas.Canvas(f)
            y = 790
            p.setFont("Helvetica-Bold", 16)
            p.drawString(40, y, "SupportFlow Prediction Report")
            y -= 28
            for r in rows:
                if y < 50:
                    p.showPage()
                    y = 790
                p.setFont("Helvetica", 10)
                p.drawString(40, y, f"{r['id']}  {r['category'][:60]}  {r['confidence']:.1%}  review={r['review']}")
                y -= 18
            p.save()
            f.seek(0)
            return send_file(f, as_attachment=True, download_name="predictions.pdf", mimetype="application/pdf")
        abort(404)

    @app.post("/daily")
    @required(True)
    def daily():
        try:
            with db() as c:
                r = send_daily(c)
                audit(c, g.user["id"], "daily report", r.get("status", "sent"))
                flash(str(r))
        except Exception as e:
            flash("Delivery failed: " + type(e).__name__, "error")
        return redirect(url_for("agents"))

    @app.route("/profile", methods=["GET", "POST"])
    @required()
    def profile():
        if request.method == "POST":
            pw = request.form.get("password", "")
            old = request.form.get("old", "")
            with db() as c:
                row = c.execute("SELECT password_hash FROM users WHERE id=?", (g.user["id"],)).fetchone()
                if len(pw) < 12 or not check_password_hash(row["password_hash"], old):
                    flash("Current password incorrect or new password too short", "error")
                else:
                    c.execute("UPDATE users SET password_hash=? WHERE id=?", (generate_password_hash(pw), g.user["id"]))
                    audit(c, g.user["id"], "password changed")
                    flash("Password changed")
        return render_template("page.html", page="Profile")

    return app
