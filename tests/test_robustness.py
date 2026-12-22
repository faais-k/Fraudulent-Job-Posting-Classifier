"""Robustness and insufficient-information behavior tests (FD-08)."""

import pytest

import app as app_mod


@pytest.fixture()
def client():
    app_mod.app.config["TESTING"] = True
    with app_mod.app.test_client() as c:
        yield c


def _apply_typos(text: str) -> str:
    # Deterministic character swap perturbation (~8% of words)
    words = text.split()
    out = []
    for i, w in enumerate(words):
        if i % 6 == 0 and len(w) > 4:
            out.append(w[0] + w[2] + w[1] + w[3:])
        else:
            out.append(w)
    return " ".join(out)


def test_api_returns_insufficient_information_for_short_description(client):
    res = client.post("/predict_api", json={"title": "Data Entry", "description": "Work fast"})
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "insufficient_information"
    assert body["prediction"] is None
    assert body["risk_level"] == "Insufficient Information"
    assert body["min_description_chars"] == app_mod.MIN_DESCRIPTION_CHARS


def test_api_returns_insufficient_information_for_empty_payload(client):
    res = client.post("/predict_api", json={})
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "insufficient_information"
    assert body["prediction"] is None


def test_form_returns_insufficient_information_without_confident_label(client):
    res = client.post("/predict", data={"title": "Job", "description": "Short text"})
    assert res.status_code == 400
    html = res.data.decode("utf-8").lower()
    assert "insufficient" in html or "too short" in html
    assert "lower risk indicators" not in html
    assert "elevated risk indicators" not in html


def test_perturbations_do_not_crash_and_are_measurable(client):
    # Synthetic handcrafted scam (NOT from EMSCAD) — measures sensitivity honestly
    scam_desc = (
        "Urgent work from home data entry clerk earn fast weekly payouts with no "
        "interview required and no experience needed. Flexible hours, instant bonus "
        "via wire transfer, contact recruiter immediately to reserve limited seats."
    )
    clean = client.post(
        "/predict_api",
        json={
            "title": "Data Entry Clerk - Work From Home",
            "description": scam_desc,
            "has_company_logo": 0,
            "has_questions": 0,
            "telecommuting": 1,
        },
    ).get_json()
    typo = client.post(
        "/predict_api",
        json={
            "title": "Data Entry Clerk - Work From Home",
            "description": _apply_typos(scam_desc),
            "has_company_logo": 0,
            "has_questions": 0,
            "telecommuting": 1,
        },
    ).get_json()
    spoofed = client.post(
        "/predict_api",
        json={
            "title": "Data Entry Clerk - Work From Home",
            "description": scam_desc,
            "company_profile": (
                "Global enterprise technology leader with Fortune 500 customers, "
                "dedicated engineering offices across North America and Europe, "
                "comprehensive benefits, and decades of industry recognition."
            ),
            "employment_type": "Full-time",
            "required_experience": "Mid-Senior level",
            "required_education": "Bachelor's Degree",
            "industry": "Computer Software",
            "function": "Engineering",
            "has_company_logo": 1,
            "has_questions": 1,
            "telecommuting": 0,
        },
    ).get_json()
    truncated = client.post(
        "/predict_api",
        json={
            "title": "Data Entry Clerk",
            "description": scam_desc[:20],
            "has_company_logo": 0,
            "has_questions": 0,
            "telecommuting": 1,
        },
    ).get_json()

    assert clean["status"] == "ok" and 0.0 <= clean["calibrated_probability"] <= 1.0
    assert typo["status"] == "ok" and 0.0 <= typo["calibrated_probability"] <= 1.0
    assert spoofed["status"] == "ok" and 0.0 <= spoofed["calibrated_probability"] <= 1.0
    # Text-only calibrated model must resist spoofed metadata flipping this probe below threshold
    assert spoofed["prediction"] == 1
    assert spoofed["calibrated_probability"] >= clean["threshold"]
    # Truncated below MIN_DESCRIPTION_CHARS must abstain rather than output a confident label
    assert truncated["status"] == "insufficient_information"
    assert truncated["prediction"] is None
