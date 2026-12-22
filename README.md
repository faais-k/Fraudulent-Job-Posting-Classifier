# JobGuard — Fraudulent Job Posting Classifier

A machine-learning web application (Flask + scikit-learn) that flags risk signals in job postings for **decision support only** — it is **not** an automated rejection tool or proof that a posting is legitimate.

> **Security warning (Pickle / Joblib):** `fraud_job_model.pkl` and `fraud_job_meta.pkl` use Python `joblib`/`pickle` serialization. **Never load pickle files from untrusted sources.** Verify the SHA-256 hash in [MODEL_CARD.md](MODEL_CARD.md) or retrain locally with `python model.py`.

## Key Features

- **Calibrated Text-Only Risk Scoring:** `TfidfVectorizer` (`stop_words="english"`, `max_features=10000`) on combined text (`text_all`) → `LinearSVC(class_weight="balanced")` wrapped in `CalibratedClassifierCV(method="sigmoid", cv=3)` fit on true class priors (`fraud_job_model.pkl`, `1.33 MB`). Structured metadata/length flags are excluded from the classifier so spoofed logo/experience/profile-length fields cannot flip predictions.
- **Validated Web & JSON API:** Shared Pydantic v2 schema (`validation.py`) on both `/predict` (form) and `/predict_api` (JSON), returning structured `400` / `415` / `422` errors on bad types, invalid flags, malformed JSON, or oversized payloads.
- **Short-Input Abstention:** Descriptions shorter than `30` characters return `status: "insufficient_information"` (`prediction: null`) instead of a confident label.
- **Train-Only Red-Flag Mining:** `chi2` n-gram mining (`red_flags.json`) is fitted strictly on the training split (`model.py` and fold-wise inside `evaluate.py`).
- **Offline Heuristic Signals:** Checks postings for sensitive personal-data requests (e.g., passport, bank account, SSN/Aadhaar) and computes an offline heuristic employer-credibility score (`trusted_companies.json`, profile length, logo flag). No online verification is performed.

## Leakage-Controlled Evaluation (December 2026)

Generated reproducibly by `python evaluate.py` (see [docs/EVALUATION.md](docs/EVALUATION.md) and `reports/evaluation.json`) on EMSCAD (`17,880` raw rows → `16,048` exact-deduped rows, SHA-256 `59253295...BF60`), `seeds = 42, 123, 2026`, 1,000-rep company-group bootstrap:

| Evaluation Stage (`uncalibrated LinearSVC, ROS, full_features, passthrough`) | n | Grouped | SVC PR-AUC (95% CI) | LogReg PR-AUC | Paired SVC − LogReg (95% CI) | Accuracy (Majority Baseline) | P / R / F1 / Spec |
|---|---|---|---|---|---|---|---|
| `i_random_5fold_raw` | `17,880 unique rows x 3 repetitions` | No | `0.8806` `[0.8612, 0.8980]` | `0.8632` | `+0.0174` `[+0.0096, +0.0251]` | `0.9749` (`0.9516`) | `0.6892 / 0.8784 / 0.7724 / 0.9798` |
| `ii_random_5fold_exact_dedup` | `16,048 unique rows x 3 repetitions` | No | `0.8514` `[0.8283, 0.8732]` | `0.8146` | `+0.0368` `[+0.0279, +0.0460]` | `0.9740` (`0.9553`) | `0.6627 / 0.8512 / 0.7452 / 0.9797` |
| **`iii_company_grouped_5fold`** | **`16,048 unique rows x 3 repetitions`** | **Yes** | **`0.5875`** `[0.4582, 0.7203]` | `0.5527` | `+0.0348` `[+0.0171, +0.0529]` | `0.9307` (`0.9553`) | `0.3588 / 0.7006 / 0.4746 / 0.9414` |
| **`iv_neardup_merged_5fold` (`cos > 0.90`)** | **`16,048 unique rows x 3 repetitions`** | **Yes** | **`0.4704`** `[0.3205, 0.6572]` | `0.4547` | `+0.0157` `[-0.0262, +0.0780]` | `0.9314` (`0.9553`) | `0.3523 / 0.6383 / 0.4540 / 0.9451` |

*(Reconciliation note: using the independent audit's unstripped `text_all` dedup `16,066` rows / `4,795` groups and `MaxAbsScaler` yields `ii: 0.8497 / 0.8777`, `iii: 0.6137 / 0.6467`, `iv: 0.4906 / 0.5147`; see [docs/EVALUATION.md](docs/EVALUATION.md) and `reports/reconciliation.json`.)*

- **Probability calibration (`iii_company_grouped_5fold`, `sigmoid`, `cv=3`):**
  - **Served architecture — `calibrated LinearSVC (balanced, text_only)`:** 3-seed pooled PR-AUC **`0.6169`** `[0.5075, 0.7248]`, Brier **`0.02634`** (seed 42 single-pass: PR-AUC `0.6138`, ROC-AUC `0.9138`, Brier `0.02660`).
  - `calibrated LinearSVC (balanced, full_features, MaxAbsScaler)`: 3-seed pooled PR-AUC **`0.6075`** `[0.4774, 0.7434]`, Brier **`0.02833`** (seed 42 single-pass: PR-AUC `0.6012`, Brier `0.02852`).
  - Reference baselines (seed 42): constant prior Brier **`0.04268`**, `calibrated LogisticRegression (full_features, MaxAbsScaler)` Brier **`0.03175`**, `uncalibrated balanced LogisticRegression` Brier **`0.06979`**. (Unscaled `passthrough` collapsed calibrated SVC to PR-AUC `0.1612` due to liblinear non-convergence; fixed by `MaxAbsScaler` and `text_only=True`.)
- **Paired metadata ablation (`iii_company_grouped_5fold`, `16,048 unique rows x 3 repetitions`, 1,000-rep company-group bootstrap):**
  - `calibrated LinearSVC (balanced, text_only)` minus `calibrated LinearSVC (balanced, full_features MaxAbsScaler)`: **`+0.0093`** **`[-0.0821, +0.0792]`** (CI includes zero).
  - `uncalibrated LinearSVC (ROS, text_only)` minus `full_features (MaxAbsScaler)`: **`+0.0126`** **`[-0.0614, +0.0734]`** (CI includes zero); minus `full_features (passthrough)`: **`+0.0694`** **`[-0.0332, +0.1563]`** (CI includes zero).
  - Choosing `text_only=True` is motivated by **spoofed-metadata resistance** and clean convergence (`0` warnings), **not** a statistically significant PR-AUC gain.
- **Default threshold:** `0.30` (configurable via `FRAUD_THRESHOLD` env var in `(0, 1)`). Notice that on raw imbalanced data, a majority-class baseline predicting "all real" achieves `0.9553` accuracy while catching zero fraud; always evaluate with PR-AUC, precision, recall, and F1.

## Known Limitations

- **Residual spoofed-text sensitivity:** Switching the served model to text-only (`text_all`) reduced the synthetic spoofed-metadata probe drop (`tests/test_robustness.py`, T5) from `0.7752 → 0.2491` (`-0.5261`, flipped to Low) to **`0.8819 → 0.8631`** (`-0.0188`, remained High; 5-fold CV mean drop `-0.5543 → -0.0533`). Because `company_profile` text is still concatenated inside `text_all`, crafted fake prose can still shift the score. Robustness is **not** solved.
- **Historical dataset shift:** EMSCAD postings (~2012–2014) do not represent modern LLM-generated scams or current job boards.
- **No external verification:** Employer credibility heuristics are purely offline.
- **No production hardening claims:** This is a local portfolio / decision-support project; do not deploy directly to the public internet without authentication, TLS, WSGI serving (e.g., Gunicorn/Waitress), rate limiting, and monitoring.

## Getting Started

**Supported Python:** `3.10+` (tested on `Python 3.10.11`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Web App

```bash
python app.py
# Defaults: host=127.0.0.1, port=5000, debug=False
# Optional env vars: FLASK_HOST, FLASK_PORT, FLASK_DEBUG, FRAUD_THRESHOLD
```

### API Example (`POST /predict_api`)

```bash
curl -X POST http://127.0.0.1:5000/predict_api \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Senior Backend Engineer",
    "description": "Design and maintain Python REST APIs and PostgreSQL pipelines with automated tests.",
    "has_company_logo": 1,
    "has_questions": 1,
    "telecommuting": 0
  }'
```

Response fields: `status` (`"ok"` or `"insufficient_information"`), `prediction` (`0`, `1`, or `null`), `risk_level`, `risk_score` (`0–100`), `calibrated_probability` (`0–1`), `threshold`, `model_calibrated`.

### Tests, Evaluation, and Retraining

```bash
pip install -r requirements-dev.txt
pytest --cov=app --cov=validation --cov=model --cov-report=term-missing
python evaluate.py --smoke           # fast CI smoke check (works without CSV)
python evaluate.py                   # full evaluation (requires fake_job_postings.csv)
python model.py                      # retrain calibrated model + train-only red_flags.json
```

See [data/README.md](data/README.md) for dataset download, expected SHA-256, and upstream license details.

## License

Source code is licensed under the [MIT License](LICENSE). The EMSCAD dataset is **not** included and remains governed by its own upstream license.
