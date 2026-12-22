# Model Card — JobGuard Fraudulent Job Posting Classifier

> **Security warning (Pickle / Joblib):** `fraud_job_model.pkl` and `fraud_job_meta.pkl` use Python `joblib`/`pickle` serialization. **Never load pickle files from untrusted sources** — unpickling can execute arbitrary code. Verify SHA-256 hashes before loading, or retrain locally with `python model.py`.

## Artifact Details

- **Model file:** `fraud_job_model.pkl` (`1,415,482` bytes / `1.35 MB`)
- **Model SHA-256:** `BB80429F1411792A5C570E9DB365AAA0AAD469CDBB72357098DE90805060CD30`
- **Metadata file:** `fraud_job_meta.pkl` (`459` bytes)
- **Architecture:** `ColumnTransformer` (`TfidfVectorizer(stop_words="english", max_features=10000)` + `OneHotEncoder(handle_unknown="ignore")` + `MaxAbsScaler` on numeric length/flag columns) → `LinearSVC(class_weight="balanced", random_state=42)` wrapped in `CalibratedClassifierCV(method="sigmoid", cv=3)` trained on true class priors (no oversampling inside calibration).
- **Default decision threshold:** `0.30` (override via `FRAUD_THRESHOLD` env var in `(0, 1)`).
- **Minimum description length:** `30` characters (shorter inputs return `insufficient_information`).

## Environment & Training Data

- **Python:** `3.10.11` (supported `3.10+`)
- **Key pins:** `scikit-learn==1.6.1`, `numpy==2.2.6`, `pandas==2.3.3`, `scipy==1.15.3`, `joblib==1.6.0`, `imbalanced-learn==0.14.2`, `Flask==3.1.3`, `pydantic==2.14.4`
- **Dataset:** EMSCAD (`fake_job_postings.csv`, `17,880` raw rows → `16,048` exact-deduped rows, SHA-256 `59253295129D8B6A27607F9904F7D4DDF4DBB0EE35E079C7EB51B58B5E62BF60`, excluded from git)
- **Split strategy:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by normalized `company_profile` (empty profiles receive unique row groups). Red-flag `chi2` terms in `red_flags.json` are mined strictly from the training split only.

## Leakage-Controlled Metrics (December 2026)

From `docs/EVALUATION.md` (`evaluate.py`, `seeds = 42, 123, 2026`, `n = 16,048 unique rows x 3 repetitions`, 1,000-rep company-group bootstrap):

- **Company-grouped 5-fold (LinearSVC baseline pipeline):** PR-AUC **`0.5875`** `[0.4582, 0.7203]`, accuracy `0.9307` (majority-class baseline `0.9553`), P/R/F1/Spec `0.3588 / 0.7006 / 0.4746 / 0.9414`.
- **Near-duplicate merged (`TF-IDF cos > 0.90`):** PR-AUC **`0.4704`** `[0.3205, 0.6572]`, accuracy `0.9314` (majority-class baseline `0.9553`), P/R/F1/Spec `0.3523 / 0.6383 / 0.4540 / 0.9451`. Paired `LinearSVC − LogisticRegression` PR-AUC diff: `+0.0157 [-0.0262, +0.0780]` (CI includes zero).
- **Calibrated `LinearSVC` (`MaxAbsScaler` + `sigmoid`, `cv=3`, seed 42, 5-fold company-grouped OOF):** PR-AUC **`0.6012`**, Brier score **`0.02852`** (constant-prior reference `0.04268`, uncalibrated balanced LogReg `0.06979`, calibrated LogReg `0.03175`).
- **Text-only metadata ablation (company-grouped 5-fold, 3 seeds):** PR-AUC **`0.6486`** `[0.5611, 0.7351]` vs full-feature `0.5875` `[0.4582, 0.7203]`.

## Intended Use

- **Decision support only** — flag postings for human review. Never use as an automated rejection mechanism or proof of legitimacy.

## Known Limitations

- **Spoofed metadata vulnerability:** In our synthetic perturbation test (`tests/test_robustness.py`), adding a polished fake company profile, logo flag, and corporate metadata dropped the same scam posting's calibrated risk score from **`0.7752` (High)** to **`0.2491` (Low)**.
- **Polished / novel scams:** Historical EMSCAD patterns (circa 2012–2014) do not reflect modern LLM-generated scams or current recruiting platforms.
- **No online verification:** Company credibility scores use offline heuristics (`trusted_companies.json`, profile length, logo flag) and do not verify domains, registries, or real employers.
- **Dataset-specific `chi2` red flags:** Automated `chi2` mining reflects undirected association in EMSCAD (including specific company names/tokens from the dataset) and is not a generalizable scam dictionary.
