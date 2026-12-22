import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder
from sklearn.svm import LinearSVC
from sklearn.metrics import average_precision_score, brier_score_loss, classification_report
from sklearn.feature_selection import chi2

import hashlib
import sklearn
import joblib
import numpy as np
import json


DATA_PATH = "fake_job_postings.csv"
MODEL_PATH = "fraud_job_model.pkl"
META_PATH = "fraud_job_meta.pkl"
RED_FLAGS_PATH = "red_flags.json"


def load_data(path: str) -> pd.DataFrame:
    """Load the fake job posting dataset."""
    df = pd.read_csv(path)

    # Drop columns that are mostly useless or IDs
    drop_cols = []
    for col in ["job_id", "salary_range", "department", "location"]:
        if col in df.columns:
            drop_cols.append(col)

    if drop_cols:
        df = df.drop(columns=drop_cols)

    return df


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning + feature engineering on the dataframe."""

    # Define column groups (based on the dataset schema)
    text_cols = ["title", "description", "requirements", "company_profile", "benefits"]

    cat_cols = [
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function",
    ]

    num_cols = ["has_company_logo", "has_questions", "telecommuting"]

    # Handle missing values
    # Text: replace NaN with empty string
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("")
        else:

            df[col] = ""

    # Categorical: replace NaN with "Unknown"
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")
        else:
            df[col] = "Unknown"


    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
        else:
            df[col] = 0

    # Combine text fields into a single feature
    df["text_all"] = (
        df["title"]
        + " "
        + df["description"]
        + " "
        + df["requirements"]
        + " "
        + df["company_profile"]
        + " "
        + df["benefits"]
    )

    # Length-based features
    df["desc_len"] = df["description"].str.len()
    df["req_len"] = df["requirements"].str.len()
    df["profile_len"] = df["company_profile"].str.len()
    df["benefits_len"] = df["benefits"].str.len()

    return df


def build_pipeline(cat_cols, num_cols) -> Pipeline:
    """Create the ColumnTransformer + LinearSVC pipeline."""

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(stop_words="english", max_features=10000), "text_all"),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("numeric", "passthrough", num_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", LinearSVC()),
        ]
    )

    return model


def generate_red_flag_patterns(df: pd.DataFrame,
                               output_path: str = RED_FLAGS_PATH,
                               top_n: int = 50) -> None:
    """
    Automatically mine red-flag n-grams that are strongly associated
    with fraudulent postings, and save them to a JSON file.

    This will be used by the Flask app instead of hardcoded keyword lists.
    """
    if "text_all" not in df.columns or "fraudulent" not in df.columns:
        print("Cannot generate red flags: 'text_all' or 'fraudulent' column missing.")
        return

    print("Generating red-flag patterns from dataset...")

    X_text = df["text_all"]
    y = df["fraudulent"]

    # Vectorize with unigrams + bigrams
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=5
    )
    X_vec = vectorizer.fit_transform(X_text)

    # chi2 to find features associated with fraud class (1)
    chi2_scores, _ = chi2(X_vec, y)
    feature_names = vectorizer.get_feature_names_out()

    # Pick top-N ngrams with highest chi2 scores
    indices = np.argsort(chi2_scores)[::-1][:top_n]
    top_terms = [feature_names[i] for i in indices]

    red_flags_dict = {
        "auto_red_flags": top_terms
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(red_flags_dict, f, indent=2, ensure_ascii=False)

    print(f"Saved top {len(top_terms)} red-flag patterns to {output_path}")


def build_calibrated_pipeline(cat_cols, num_cols, seed: int = 42, cv: int = 3, text_only: bool = True) -> CalibratedClassifierCV:
    """Create a Platt-calibrated (sigmoid) LinearSVC pipeline.

    Defaults to text_only=True because company-grouped CV showed metadata/length
    features slightly lowered PR-AUC (0.6012 vs 0.6138), worsened Brier score
    (0.02852 vs 0.02660), and allowed spoofed legitimate metadata to flip a
    scam probe from 0.7208 (High) to 0.1666 (Low). With text_only=True, the
    same spoofed-metadata probe stayed at 0.8118 (delta -0.0533).
    """
    transformers = [
        ("text", TfidfVectorizer(stop_words="english", max_features=10000), "text_all"),
    ]
    if not text_only:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols))
        transformers.append(("numeric", MaxAbsScaler(), num_cols))
    preprocessor = ColumnTransformer(transformers=transformers)
    base = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", LinearSVC(class_weight="balanced", random_state=seed)),
        ]
    )
    return CalibratedClassifierCV(estimator=base, method="sigmoid", cv=cv)


def _dedup_and_group(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    key = df["text_all"].fillna("").astype(str).str.strip()
    dedup = df.loc[~key.duplicated(keep="first")].reset_index(drop=True)
    groups = []
    for idx, val in enumerate(dedup["company_profile"].fillna("").astype(str)):
        norm = " ".join(val.lower().split())
        if not norm:
            groups.append(f"__empty_{idx}")
        else:
            groups.append(f"co_{hashlib.sha1(norm.encode('utf-8')).hexdigest()[:16]}")
    return dedup, np.asarray(groups, dtype=object)


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    print("Loading data...")
    df = load_data(DATA_PATH)

    print("Preprocessing dataframe...")
    df = preprocess_dataframe(df)

    cat_cols = [
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function",
    ]

    num_cols = [
        "has_company_logo",
        "has_questions",
        "telecommuting",
        "desc_len",
        "req_len",
        "profile_len",
        "benefits_len",
    ]

    # Exact deduplication + company-grouped split (consistent with evaluate.py)
    dedup_df, groups = _dedup_and_group(df)
    X = dedup_df[["text_all"] + cat_cols + num_cols]
    y = dedup_df["fraudulent"].astype(int)

    print("Company-grouped 80/20 split...")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print("Building calibrated text-only pipeline (sigmoid, cv=3, true class prior)...")
    model = build_calibrated_pipeline(cat_cols, num_cols, seed=42, cv=3, text_only=True)

    print("Training model...")
    model.fit(X_train, y_train)

    print("Evaluating on grouped holdout...")
    default_threshold = 0.30
    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= default_threshold).astype(int)
    print(f"PR-AUC: {average_precision_score(y_test, probs):.4f} | Brier: {brier_score_loss(y_test, probs):.5f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    print(f"Saving model to {MODEL_PATH} ...")
    joblib.dump(model, MODEL_PATH)

    meta = {
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "text_only": True,
        "calibrated": True,
        "calibration_method": "sigmoid",
        "calibration_cv": 3,
        "default_threshold": default_threshold,
        "min_description_chars": 30,
        "sklearn_version": sklearn.__version__,
        "dataset_sha256": _file_sha256(DATA_PATH),
    }
    print(f"Saving metadata to {META_PATH} ...")
    joblib.dump(meta, META_PATH)

    # Fit chi2 red-flag mining on training split only to prevent test-set leakage
    train_df = X_train.assign(fraudulent=y_train)
    generate_red_flag_patterns(train_df, RED_FLAGS_PATH, top_n=50)

    print("Done.")


if __name__ == "__main__":
    main()
