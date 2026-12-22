from flask import Flask, request, jsonify, render_template
from pydantic import ValidationError
from werkzeug.exceptions import BadRequest
import joblib
import pandas as pd
import os
import json
import difflib

from validation import JobPostingInput, format_validation_errors


# Load model and metadata
model_path = "fraud_job_model.pkl"
meta_path = "fraud_job_meta.pkl"

if not os.path.exists(model_path) or not os.path.exists(meta_path):
    raise FileNotFoundError(f"Model files not found. Please ensure {model_path} and {meta_path} exist.")

model = joblib.load(model_path)
meta = joblib.load(meta_path)
cat_cols = meta["cat_cols"]
num_cols = meta["num_cols"]
DEFAULT_THRESHOLD = float(meta.get("default_threshold", 0.30))
MIN_DESCRIPTION_CHARS = int(meta.get("min_description_chars", 30))


def get_fraud_threshold() -> float:
    """Return configured classification threshold in (0, 1), defaulting safely."""
    raw = os.getenv("FRAUD_THRESHOLD", "").strip()
    if raw:
        try:
            val = float(raw)
            if 0.0 < val < 1.0:
                return val
        except ValueError:
            pass
    return DEFAULT_THRESHOLD


def score_posting(X_new: pd.DataFrame) -> dict:
    """Compute calibrated probability (when supported), risk score, and prediction."""
    threshold = get_fraud_threshold()
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(X_new)[0, 1])
        risk_score = round(prob * 100.0, 1)
        base_pred = int(prob >= threshold)
        if prob >= 0.70:
            risk_level_short = "High"
            risk_level_long = "High – Elevated Fraud Risk Indicators"
        elif prob >= threshold:
            risk_level_short = "Medium"
            risk_level_long = "Medium – Moderate Risk Indicators (Review Carefully)"
        else:
            risk_level_short = "Low"
            risk_level_long = "Low – Lower Risk Indicators (Not a Guarantee)"
        return {
            "prediction": base_pred,
            "calibrated_probability": round(prob, 4),
            "risk_score": risk_score,
            "threshold": threshold,
            "model_calibrated": True,
            "risk_level_short": risk_level_short,
            "risk_level_long": risk_level_long,
        }

    # Backwards-compatible fallback for uncalibrated decision_function models
    margin = float(model.decision_function(X_new)[0])
    clipped = max(min(margin, 5.0), -5.0)
    risk_score = round((clipped + 5.0) / 10.0 * 100.0, 1)
    if margin > 0.8:
        base_pred = 1
        risk_level_short = "High"
        risk_level_long = "High – Elevated Fraud Risk Indicators"
    elif margin < -0.8:
        base_pred = 0
        risk_level_short = "Low"
        risk_level_long = "Low – Lower Risk Indicators (Not a Guarantee)"
    else:
        base_pred = int(model.predict(X_new)[0])
        risk_level_short = "Medium"
        risk_level_long = "Medium – Moderate Risk Indicators (Review Carefully)"
    return {
        "prediction": base_pred,
        "calibrated_probability": None,
        "risk_score": risk_score,
        "threshold": threshold,
        "model_calibrated": False,
        "risk_level_short": risk_level_short,
        "risk_level_long": risk_level_long,
    }

app = Flask(__name__)

import json

# Load red-flag patterns from JSON
RED_FLAG_GROUPS = {}

red_flags_path = "red_flags.json"
if os.path.exists(red_flags_path):
    with open(red_flags_path, "r", encoding="utf-8") as f:
        data = json.load(f)

        auto_flags = data.get("auto_red_flags", [])
        RED_FLAG_GROUPS["auto"] = auto_flags
else:
    # Fallback default patterns if JSON missing
    RED_FLAG_GROUPS = {
        "money": [
            "earn per week", "daily payment", "high payout",
            "instant payment", "commission based", "unlimited income"
        ],
        "no_process": [
            "no interview", "no experience needed", "100% guarantee",
            "instant approval", "join immediately"
        ],
        "too_good": [
            "work from home and earn", "make money from home",
            "urgent requirement", "limited seats only"
        ]
    }


# Personal data leak terms
PERSONAL_DATA_PATTERNS = [
    "aadhaar", "aadhar", "pan card", "passport", "bank account",
    "ifsc", "cvv", "social security", "id card", "driver's license"
]

# Employer credibility config
TRUSTED_COMPANIES = []
trusted_path = "trusted_companies.json"
if os.path.exists(trusted_path):
    try:
        with open(trusted_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            TRUSTED_COMPANIES = data.get("trusted_companies", [])
    except Exception as e:
        print("Error loading trusted_companies.json:", e)


def compute_employer_credibility(company_name: str,
                                 company_profile: str,
                                 has_company_logo: int,
                                 industry: str,
                                 telecommuting: int) -> int:
    """
    Compute a simple 0-100 employer credibility score using
    offline signals + hooks for future online checks.
    """

    score = 50  # base

    name_clean = (company_name or "").strip()
    profile_len = len(company_profile or "")
    industry_clean = (industry or "").strip()

    # 1. Company logo is a strong positive signal
    if has_company_logo:
        score += 15
    else:
        score -= 10

    # 2. Reasonable company profile length
    if profile_len > 300:
        score += 15
    elif profile_len < 50:
        score -= 10

    # 3. Industry known vs Unknown/Other
    if industry_clean.lower() not in ["unknown", "", "other"]:
        score += 5
    else:
        score -= 5

    # 4. Telecommuting with no logo is a bit suspicious
    if telecommuting == 1 and not has_company_logo:
        score -= 10

    # 5. Fuzzy match against trusted companies list (offline)
    if name_clean and TRUSTED_COMPANIES:
        best_match = difflib.get_close_matches(name_clean, TRUSTED_COMPANIES, n=1, cutoff=0.7)
        if best_match:
            score += 15



    # clip to [0, 100]
    score = max(0, min(100, score))
    return int(score)



@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Validate form fields with shared Pydantic schema
        raw_form = {k: request.form.get(k) for k in request.form.keys()}
        try:
            posting = JobPostingInput.model_validate(raw_form)
        except ValidationError as exc:
            details = format_validation_errors(exc)
            msg = "; ".join(f"{d['field']}: {d['message']}" for d in details)
            return render_template("index.html", error=f"Invalid input — {msg}"), 422

        title = posting.title
        company_profile = posting.company_profile
        industry = posting.industry
        has_company_logo = posting.has_company_logo
        telecommuting = posting.telecommuting
        text_all = posting.combined_text()

        # Abstain instead of returning a confident label when description is too short
        if len(posting.description) < MIN_DESCRIPTION_CHARS or len(text_all.split()) < 5:
            return render_template(
                "index.html",
                error=(
                    f"Insufficient information: please provide a job description of at least "
                    f"{MIN_DESCRIPTION_CHARS} characters and 5 words."
                ),
            ), 400

        # Build dataframe for model
        X_new = pd.DataFrame([posting.to_feature_row()])

        # Red flag phrase scanning
        text_lower = text_all.lower()
        red_flags_found = []

        for group, phrases in RED_FLAG_GROUPS.items():
            for phrase in phrases:
                if phrase in text_lower:
                    red_flags_found.append(phrase)

        red_flags_clean = sorted(set(red_flags_found))
        red_flags_display = ", ".join(red_flags_clean) if red_flags_clean else "None detected"


        # Personal data risk
        personal_hits = [p for p in PERSONAL_DATA_PATTERNS if p in text_lower]

        if personal_hits:
            personal_risk = f"High (mentions: {', '.join(personal_hits)})"
        else:
            personal_risk = "Low"

        # Model calibrated probability & risk level (decision support only)
        scored = score_posting(X_new)
        base_pred = scored["prediction"]
        risk_level = scored["risk_level_long"]
        fraud_semantic_score = scored["risk_score"]

        # Flag as elevated risk if sensitive personal data is requested
        if personal_hits:
            base_pred = 1
            risk_level = "High – Posting requests sensitive personal information"

        # Make sure label is consistent with final base_pred
        label = "Elevated Risk" if base_pred == 1 else "Lower Risk"

        # Employer credibility score (0-100)
        employer_name = title
        employer_credibility = compute_employer_credibility(
            company_name=employer_name,
            company_profile=company_profile,
            has_company_logo=has_company_logo,
            industry=industry,
            telecommuting=telecommuting
        )

        return render_template("result.html",
                               label=label,
                               prediction=int(base_pred),
                               red_flags=red_flags_display,
                               personal_risk=personal_risk,
                               risk_level=risk_level,
                               fraud_semantic_score=fraud_semantic_score,
                               calibrated_probability=scored["calibrated_probability"],
                               threshold=scored["threshold"],
                               model_calibrated=scored["model_calibrated"],
                               employer_credibility=employer_credibility)



    except Exception as e:
        print(f"Error in predict: {str(e)}")
        return render_template("index.html", 
                             error="An error occurred while processing your request. Please try again.")


# API Route
@app.route("/predict_api", methods=["POST"])
def predict_api():
    if not request.is_json:
        return jsonify({"error": "Request Content-Type must be application/json."}), 415

    try:
        data = request.get_json(silent=False)
    except BadRequest:
        return jsonify({"error": "Malformed JSON payload."}), 400

    if not isinstance(data, dict):
        return jsonify({"error": "JSON payload must be an object."}), 400

    try:
        posting = JobPostingInput.model_validate(data)
    except ValidationError as exc:
        return jsonify(
            {"error": "Validation failed", "details": format_validation_errors(exc)}
        ), 422

    if len(posting.description) < MIN_DESCRIPTION_CHARS:
        return jsonify({
            "status": "insufficient_information",
            "prediction": None,
            "risk_level": "Insufficient Information",
            "risk_score": None,
            "calibrated_probability": None,
            "threshold": get_fraud_threshold(),
            "min_description_chars": MIN_DESCRIPTION_CHARS,
            "message": (
                f"Job description must be at least {MIN_DESCRIPTION_CHARS} characters "
                "to produce a risk estimate."
            ),
        })

    X_new = pd.DataFrame([posting.to_feature_row()])

    scored = score_posting(X_new)

    return jsonify({
        "status": "ok",
        "prediction": scored["prediction"],
        "risk_level": scored["risk_level_short"],
        "risk_score": scored["risk_score"],
        "calibrated_probability": scored["calibrated_probability"],
        "threshold": scored["threshold"],
        "model_calibrated": scored["model_calibrated"],
    })


def get_server_config() -> dict:
    """Resolve Flask runtime configuration with safe localhost, non-debug defaults."""
    debug = os.getenv("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"}
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    return {"host": host, "port": port, "debug": debug}


if __name__ == "__main__":
    app.run(**get_server_config())
