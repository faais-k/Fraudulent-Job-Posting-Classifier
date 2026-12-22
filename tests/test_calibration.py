"""Tests for probability calibration, configurable threshold, and UI wording (FD-07)."""

import pytest

import app as app_mod


@pytest.fixture()
def client():
    app_mod.app.config["TESTING"] = True
    with app_mod.app.test_client() as c:
        yield c


def _sample_payload(**overrides):
    data = {
        "title": "Software Engineer",
        "description": (
            "Develop backend Python APIs and automated integration tests for our "
            "enterprise SaaS platform with structured code reviews and mentorship."
        ),
        "requirements": "Python, SQL, REST APIs, Git.",
        "company_profile": "Established software engineering firm founded in 2012.",
        "benefits": "Health insurance, 401k matching, paid vacation.",
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Computer Software",
        "function": "Engineering",
        "has_company_logo": 1,
        "has_questions": 1,
        "telecommuting": 0,
    }
    data.update(overrides)
    return data


def test_api_exposes_calibrated_probability_risk_score_and_threshold(client):
    res = client.post("/predict_api", json=_sample_payload())
    assert res.status_code == 200
    body = res.get_json()
    assert body["model_calibrated"] is True
    assert 0.0 <= body["calibrated_probability"] <= 1.0
    assert 0.0 <= body["risk_score"] <= 100.0
    assert abs(body["risk_score"] - round(body["calibrated_probability"] * 100, 1)) <= 0.1
    assert 0.0 < body["threshold"] < 1.0


def test_threshold_env_override_controls_prediction(client, monkeypatch):
    monkeypatch.setenv("FRAUD_THRESHOLD", "0.0001")
    low_thr = client.post("/predict_api", json=_sample_payload()).get_json()
    assert low_thr["threshold"] == pytest.approx(0.0001)
    assert low_thr["prediction"] == 1

    monkeypatch.setenv("FRAUD_THRESHOLD", "0.9999")
    high_thr = client.post("/predict_api", json=_sample_payload()).get_json()
    assert high_thr["threshold"] == pytest.approx(0.9999)
    assert high_thr["prediction"] == 0


def test_invalid_threshold_env_falls_back_safely(monkeypatch):
    monkeypatch.setenv("FRAUD_THRESHOLD", "not-a-number")
    thr = app_mod.get_fraud_threshold()
    assert 0.0 < thr < 1.0


def test_result_template_uses_risk_score_wording_not_certainty(client):
    res = client.post("/predict", data=_sample_payload())
    assert res.status_code == 200
    html = res.data.decode("utf-8").lower()
    assert "verified safe" not in html
    assert "verified: legitimate posting" not in html
    assert "risk score" in html
    assert "decision support" in html or "decision-support" in html
