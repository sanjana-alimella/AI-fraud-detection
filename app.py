import os
from datetime import datetime
from functools import wraps

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

from utils.db import (
    admin_exists,
    count_transaction_id_occurrences,
    fetch_latest_transaction_by_id,
    fetch_dashboard_stats,
    fetch_heatmap_data,
    fetch_recent_alerts,
    fetch_transactions,
    init_db,
    insert_transaction,
    register_admin,
    verify_admin,
)
from utils.image_ocr import run_ocr_pipeline
from utils.model_inference import predict_transaction
from utils.parser import parse_ocr_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "database", "fraud_detection.db")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET", "change-this-secret-key")
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["DB_PATH"] = DB_PATH
app.config["MODEL_DIR"] = MODEL_DIR

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")


os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "database"), exist_ok=True)
init_db(DB_PATH)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped


def admin_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not session.get("admin_logged_in"):
            return redirect(url_for("admin_login"))
        return view_func(*args, **kwargs)

    return wrapped


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("logged_in"):
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        env_match = (username == ADMIN_USERNAME and password == ADMIN_PASSWORD)
        db_match = verify_admin(DB_PATH, username, password)

        if env_match or db_match:
            session["logged_in"] = True
            session["username"] = username
            return redirect(url_for("index"))

        flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("logged_in", None)
    session.pop("username", None)
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    return render_template("index.html")


@app.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/analyze", methods=["POST"])
@login_required
def analyze():
    if "screenshot" not in request.files:
        flash("No screenshot file provided.", "danger")
        return redirect(url_for("index"))

    uploaded_file = request.files["screenshot"]
    if uploaded_file.filename == "":
        flash("Please choose a screenshot file.", "warning")
        return redirect(url_for("index"))

    if not allowed_file(uploaded_file.filename):
        flash("Unsupported file format. Use PNG, JPG, JPEG, or WEBP.", "danger")
        return redirect(url_for("index"))

    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    filename = f"{timestamp}_{secure_filename(uploaded_file.filename)}"
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    uploaded_file.save(file_path)

    try:
        ocr_payload = run_ocr_pipeline(file_path)
        extracted_text = ocr_payload["text"]
        parsed = parse_ocr_text(extracted_text)

        prediction = predict_transaction(parsed, MODEL_DIR)

        # Detect exact duplicates vs. edited/fake variants with same transaction ID.
        # Exact duplicates (same TxnID + same amount + same receiver) should stay safe.
        # Conflicting changes (same TxnID but different amount/UPI/receiver) → suspicious.
        duplicate_count = count_transaction_id_occurrences(DB_PATH, parsed.get("transaction_id"))
        previous = fetch_latest_transaction_by_id(DB_PATH, parsed.get("transaction_id"))
        mismatch_count = 0

        if previous:
            prev_amount = previous.get("amount")
            curr_amount = parsed.get("amount")
            if prev_amount is not None and curr_amount is not None and abs(float(prev_amount) - float(curr_amount)) >= 1.0:
                mismatch_count += 1

            prev_upi = (previous.get("upi_id") or "").strip().lower()
            curr_upi = (parsed.get("upi_id") or "").strip().lower()
            # Only count as mismatch if both are present and different
            if prev_upi and curr_upi and prev_upi != curr_upi:
                mismatch_count += 1

            prev_receiver = (previous.get("receiver_name") or "").strip().lower()
            curr_receiver = (parsed.get("receiver_name") or "").strip().lower()
            if prev_receiver and curr_receiver and prev_receiver != curr_receiver:
                mismatch_count += 1

            prev_time = (previous.get("transaction_time") or "").strip()
            curr_time = (parsed.get("transaction_time") or "").strip()
            if prev_time and curr_time and prev_time != curr_time:
                mismatch_count += 1

        base_prob = float(prediction.get("fraud_probability", 0.0))
        adjusted_prob = base_prob

        # Only escalate if there are actual mismatches. Exact duplicates don't escalate.
        if mismatch_count >= 2:
            # Strong signal of edited/replayed proof: multiple field conflicts
            adjusted_prob = max(adjusted_prob, 0.75)
        elif mismatch_count == 1:
            # Weak signal: one field mismatch, still risky but not definitive
            adjusted_prob = max(adjusted_prob, 0.55)
        # If mismatch_count == 0 (exact duplicate), keep original ML prediction.

        prediction["fraud_probability"] = round(min(0.95, adjusted_prob), 4)
        if adjusted_prob >= 0.75:
            prediction["label"] = "Fraudulent Transaction"
            prediction["risk_level"] = "High"
        elif adjusted_prob >= 0.40:
            prediction["label"] = "Suspicious Transaction"
            prediction["risk_level"] = "Medium"
        else:
            prediction["label"] = "Safe Transaction"
            prediction["risk_level"] = "Low"

        model_scores = prediction.get("model_scores") or {}
        model_scores["duplicate_transaction_id_count"] = duplicate_count
        model_scores["duplicate_field_mismatches"] = mismatch_count
        prediction["model_scores"] = model_scores

        record = {
            "image_path": file_path,
            "raw_ocr_text": extracted_text,
            "transaction_id": parsed.get("transaction_id"),
            "upi_id": parsed.get("upi_id"),
            "amount": parsed.get("amount", 0.0),
            "transaction_time": parsed.get("transaction_time"),
            "payment_status": parsed.get("payment_status"),
            "receiver_name": parsed.get("receiver_name"),
            "prediction_label": prediction["label"],
            "fraud_probability": prediction["fraud_probability"],
            "risk_level": prediction["risk_level"],
            "is_alert": 1 if prediction["label"] == "Fraudulent Transaction" else 0,
        }
        insert_transaction(DB_PATH, record)

        return render_template(
            "result.html",
            image_name=filename,
            extracted_text=extracted_text,
            parsed=parsed,
            prediction=prediction,
        )
    except Exception as exc:
        flash(f"Failed to analyze screenshot: {exc}", "danger")
        return redirect(url_for("index"))


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        # Accept env-var default credentials OR a registered DB account.
        env_match = (username == ADMIN_USERNAME and password == ADMIN_PASSWORD)
        db_match = verify_admin(DB_PATH, username, password)

        if env_match or db_match:
            session["admin_logged_in"] = True
            session["admin_username"] = username
            return redirect(url_for("dashboard"))

        flash("Invalid username or password.", "danger")

    return render_template("admin_login.html")


@app.route("/admin/register", methods=["GET", "POST"])
def admin_register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not username or not password:
            flash("Username and password are required.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "warning")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        elif admin_exists(DB_PATH, username):
            flash("Username already taken. Choose a different one.", "warning")
        else:
            register_admin(DB_PATH, username, password)
            flash("Account created successfully! You can now log in.", "success")
            return redirect(url_for("admin_login"))

    return render_template("register.html")


@app.route("/admin/logout")
def admin_logout():
    session.pop("admin_logged_in", None)
    return redirect(url_for("admin_login"))


@app.route("/admin/dashboard")
@admin_required
def dashboard():
    stats = fetch_dashboard_stats(DB_PATH)
    return render_template("dashboard.html", stats=stats)


@app.route("/admin/history")
@admin_required
def history():
    label = request.args.get("label", "")
    start_date = request.args.get("start_date", "")
    end_date = request.args.get("end_date", "")
    rows = fetch_transactions(DB_PATH, label=label, start_date=start_date, end_date=end_date)
    return render_template(
        "history.html",
        rows=rows,
        label=label,
        start_date=start_date,
        end_date=end_date,
    )


@app.route("/api/dashboard/stats")
@admin_required
def api_dashboard_stats():
    return jsonify(fetch_dashboard_stats(DB_PATH))


@app.route("/api/dashboard/heatmap")
@admin_required
def api_heatmap():
    return jsonify(fetch_heatmap_data(DB_PATH))


@app.route("/api/dashboard/alerts")
@admin_required
def api_alerts():
    return jsonify(fetch_recent_alerts(DB_PATH))


if __name__ == "__main__":
    app.run(debug=True)
