"""Core unit and API integration tests for model.py and app.py (FD-06)."""

import joblib
import numpy as np
import pandas as pd
import pytest

import app as app_mod
import model as model_mod


@pytest.fixture()
def client():
    app_mod.app.config["TESTING"] = True
    with app_mod.app.test_client() as c:
        yield c


def test_load_data_drops_id_and_unused_columns(tmp_path):
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(
        [
            {
                "job_id": 1,
                "salary_range": "100-200",
                "department": "Eng",
                "location": "US, CA",
                "title": "Engineer",
                "description": "Write Python code and tests.",
                "fraudulent": 0,
            }
        ]
    ).to_csv(csv_path, index=False)
    df = model_mod.load_data(str(csv_path))
    for col in ("job_id", "salary_range", "department", "location"):
        assert col not in df.columns
    assert "title" in df.columns
    assert "description" in df.columns


def test_preprocess_dataframe_fills_missing_and_computes_lengths():
    df = pd.DataFrame([{"title": "Dev", "description": "Hello world"}])
    out = model_mod.preprocess_dataframe(df)
    assert out.loc[0, "requirements"] == ""
    assert out.loc[0, "employment_type"] == "Unknown"
    assert out.loc[0, "has_company_logo"] == 0
    assert out.loc[0, "desc_len"] == len("Hello world")
    assert out.loc[0, "req_len"] == 0
    assert "Dev" in out.loc[0, "text_all"]
    assert "Hello world" in out.loc[0, "text_all"]


def test_saved_model_and_meta_load_and_predict_shape():
    loaded_model = joblib.load(model_mod.MODEL_PATH)
    loaded_meta = joblib.load(model_mod.META_PATH)
    assert "cat_cols" in loaded_meta and "num_cols" in loaded_meta
    row = pd.DataFrame(
        [
            {
                "text_all": "Software Engineer building reliable backend services and APIs",
                "employment_type": "Full-time",
                "required_experience": "Mid-Senior level",
                "required_education": "Bachelor's Degree",
                "industry": "Computer Software",
                "function": "Engineering",
                "has_company_logo": 1,
                "has_questions": 1,
                "telecommuting": 0,
                "desc_len": 58,
                "req_len": 0,
                "profile_len": 0,
                "benefits_len": 0,
            }
        ]
    )
    pred = loaded_model.predict(row)
    assert pred.shape == (1,)
    assert int(pred[0]) in (0, 1)


def test_pipeline_determinism_with_fixed_seed():
    rows = []
    for i in range(40):
        fraud = int(i % 4 == 0)
        rows.append(
            {
                "title": "Data Entry" if fraud else "Software Engineer",
                "description": (
                    f"Earn cash daily no experience urgent payout {i}"
                    if fraud
                    else f"Build tested python services postgres docker {i}"
                ),
                "requirements": "None" if fraud else "Python SQL",
                "company_profile": "" if fraud else f"Company {i}",
                "benefits": "Instant pay" if fraud else "Health",
                "employment_type": "Part-time" if fraud else "Full-time",
                "required_experience": "Entry level",
                "required_education": "Unknown",
                "industry": "Unknown",
                "function": "Engineering",
                "has_company_logo": 0 if fraud else 1,
                "has_questions": 0,
                "telecommuting": fraud,
                "fraudulent": fraud,
            }
        )
    df = model_mod.preprocess_dataframe(pd.DataFrame(rows))
    cat_cols = ["employment_type", "required_experience", "required_education", "industry", "function"]
    num_cols = ["has_company_logo", "has_questions", "telecommuting", "desc_len", "req_len", "profile_len", "benefits_len"]
    X = df[["text_all"] + cat_cols + num_cols]
    y = df["fraudulent"]
    p1 = model_mod.build_pipeline(cat_cols, num_cols)
    p1.named_steps["clf"].set_params(random_state=42)
    p2 = model_mod.build_pipeline(cat_cols, num_cols)
    p2.named_steps["clf"].set_params(random_state=42)
    p1.fit(X, y)
    p2.fit(X, y)
    np.testing.assert_array_equal(p1.predict(X), p2.predict(X))


def test_home_route_renders(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"JobGuard" in res.data


def test_compute_employer_credibility_bounds_and_signals():
    high = app_mod.compute_employer_credibility(
        company_name="Microsoft",
        company_profile="A" * 350,
        has_company_logo=1,
        industry="Computer Software",
        telecommuting=0,
    )
    low = app_mod.compute_employer_credibility(
        company_name="",
        company_profile="hi",
        has_company_logo=0,
        industry="Unknown",
        telecommuting=1,
    )
    assert 0 <= low < high <= 100
    assert high >= 85
    assert low <= 25


def test_predict_form_flags_sensitive_personal_data(client):
    res = client.post(
        "/predict",
        data={
            "title": "Remote Assistant",
            "description": (
                "Great remote role helping clients process forms. Please send your "
                "bank account and passport copy immediately during onboarding."
            ),
            "requirements": "Basic computer literacy and email access.",
            "company_profile": "Global consulting firm established in 2010 with offices worldwide.",
            "has_company_logo": "1",
            "has_questions": "0",
            "telecommuting": "0",
        },
    )
    assert res.status_code == 200
    assert b"bank account" in res.data.lower()
    assert b"passport" in res.data.lower()


def test_predict_form_rejects_very_short_input(client):
    res = client.post("/predict", data={"title": "Job", "description": "Too short"})
    assert res.status_code == 400
    assert b"insufficient information" in res.data.lower()
