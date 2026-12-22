# Model Card — JobGuard Fraudulent Job Posting Classifier

> **Security warning (Pickle / Joblib):** `fraud_job_model.pkl` and `fraud_job_meta.pkl` use Python `joblib`/`pickle` serialization. **Never load pickle files from untrusted sources** — unpickling can execute arbitrary code. Verify SHA-256 hashes before loading, or retrain locally with `python model.py`.

## Artifact Details

- **Model file:** `fraud_job_model.pkl` (`1,393,514` bytes / `1.33 MB`)
- **Model SHA-256:** `E024BA72C4F8BB3150BA69F484480A37BD52DCBC9417F0F6042985AFDA754B6E`
- **Metadata file:** `fraud_job_meta.pkl` (`472` bytes)
- **Architecture:** `ColumnTransformer` (`TfidfVectorizer(stop_words="english", max_features=10000)` on `text_all` only) → `LinearSVC(class_weight="balanced", random_state=42)` wrapped in `CalibratedClassifierCV(method="sigmoid", cv=3)` trained on true class priors (no oversampling inside calibration; spoofable categorical/numeric metadata flags excluded).
- **Default decision threshold:** `0.30` (override via `FRAUD_THRESHOLD` env var in `(0, 1)`).
- **Minimum description length:** `30` characters (shorter inputs return `insufficient_information`).

## Environment & Training Data

- **Python:** `3.10.11` (supported `3.10+`)
- **Key pins:** `scikit-learn==1.6.1`, `numpy==2.2.6`, `pandas==2.3.3`, `scipy==1.15.3`, `joblib==1.6.0`, `imbalanced-learn==0.14.2`, `Flask==3.1.3`, `pydantic==2.14.4`
- **Dataset:** EMSCAD (`fake_job_postings.csv`, `17,880` raw rows → `16,048` exact-deduped rows, SHA-256 `59253295129D8B6A27607F9904F7D4DDF4DBB0EE35E079C7EB51B58B5E62BF60`, excluded from git)
- **Split strategy:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by normalized `company_profile` (empty profiles receive unique row groups). Red-flag `chi2` terms in `red_flags.json` are mined strictly from the training split only.

## Leakage-Controlled Metrics (December 2026)

From `docs/EVALUATION.md` (`evaluate.py`, `reports/reconciliation.json`, `seeds = 42, 123, 2026`, `n = 16,048 unique rows x 3 repetitions`, 1,000-rep company-group bootstrap):

- **Company-grouped 5-fold (`uncalibrated LinearSVC, ROS, full_features, passthrough`):** PR-AUC **`0.5875`** `[0.4582, 0.7203]`, accuracy `0.9307` (majority-class baseline `0.9553`), P/R/F1/Spec `0.3588 / 0.7006 / 0.4746 / 0.9414`.
- **Near-duplicate merged (`TF-IDF cos > 0.90`, `uncalibrated LinearSVC, ROS, full_features, passthrough`):** PR-AUC **`0.4704`** `[0.3205, 0.6572]`, accuracy `0.9314` (majority-class baseline `0.9553`), P/R/F1/Spec `0.3523 / 0.6383 / 0.4540 / 0.9451`. Paired `LinearSVC − LogisticRegression` PR-AUC diff: `+0.0157 [-0.0262, +0.0780]` (CI includes zero).
- **Served architecture — `calibrated LinearSVC (balanced, sigmoid cv=3, text_only)` (company-grouped 5-fold):** 3-seed pooled PR-AUC **`0.6169`** `[0.5075, 0.7248]`, Brier **`0.02634`** (vs `calibrated LinearSVC (balanced, full_features MaxAbsScaler)` PR-AUC `0.6075` `[0.4774, 0.7434]` / Brier `0.02833`, constant-prior `0.04268`; seed 42 single-pass: `text_only` PR-AUC `0.6138`, ROC-AUC `0.9138`, Brier `0.02660` vs `full_features MaxAbsScaler` `0.6012` / `0.02852`, `calibrated LogReg` `0.03175`, `uncalibrated balanced LogReg` `0.06979`).
- **Paired `text_only − full_features` PR-AUC (company-grouped 5-fold, 3 seeds, 1,000-rep company-group bootstrap):**
  - `calibrated LinearSVC (balanced, text_only − full_features MaxAbsScaler)`: **`+0.0093 [-0.0821, +0.0792]`** (CI includes zero).
  - `uncalibrated LinearSVC (ROS, text_only − full_features MaxAbsScaler)`: **`+0.0126 [-0.0614, +0.0734]`** (CI includes zero).
  - `uncalibrated LinearSVC (ROS, text_only − full_features passthrough)`: **`+0.0694 [-0.0332, +0.1563]`** (CI includes zero).
  - Selecting `text_only=True` is driven by **spoofed-metadata resistance** and clean convergence, not a statistically significant PR-AUC gain.
- **Served model grouped holdout (`calibrated LinearSVC, text_only`, single split fold 0, seed 42, `n=2,822`):** PR-AUC `0.8015`, Brier `0.01992` (do not cite single-fold holdout in place of 5-fold CV above).
- **Reconciliation with independent audit (`16,066` unstripped rows / `4,795` groups):** see `docs/EVALUATION.md` for the `dedup × scaler` attribution table and unscaled calibration collapse (`0.1612` / fold-0 `0.1655` → `0.8071` with `MaxAbsScaler`).

## Intended Use

- **Decision support only** — flag postings for human review. Never use as an automated rejection mechanism or proof of legitimacy.

## Known Limitations

- **Residual spoofed-text sensitivity:** Dropping categorical/numeric metadata flags cut the synthetic spoofed-metadata probe drop (`tests/test_robustness.py`, T5) from `0.7752 → 0.2491` (`-0.5261`, flipped to Low) to **`0.8819 → 0.8631`** (`-0.0188`, stayed High; 5-fold CV average drop `-0.5543 → -0.0533`). Because `company_profile` text remains concatenated inside `text_all`, heavily crafted fake company text can still nudge the risk score; spoofing is mitigated on structured metadata, **not** solved generally.
- **Polished / novel scams:** Historical EMSCAD patterns (circa 2012–2014) do not reflect modern LLM-generated scams or current recruiting platforms.
- **No online verification:** Company credibility scores use offline heuristics (`trusted_companies.json`, profile length, logo flag) and do not verify domains, registries, or real employers.
- **Dataset-specific `chi2` red flags:** Automated `chi2` mining reflects undirected association in EMSCAD (including specific company names/tokens from the dataset) and is not a generalizable scam dictionary.
