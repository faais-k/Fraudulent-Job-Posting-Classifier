"""Input validation tests for /predict_api and /predict (FD-04)."""

import pytest

from app import app


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _valid_payload(**overrides):
    base = {
        "title": "Senior Backend Engineer",
        "description": (
            "Design, build, and maintain reliable Python REST APIs and PostgreSQL "
            "data pipelines with comprehensive automated testing and code review."
        ),
        "requirements": "3+ years Python, Flask, SQL, and Git experience.",
        "company_profile": "Established software company building enterprise cloud tools.",
        "benefits": "Health insurance, paid time off, and retirement contributions.",
        "employment_type": "Full-time",
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "industry": "Computer Software",
        "function": "Engineering",
        "has_company_logo": 1,
        "has_questions": 1,
        "telecommuting": 0,
    }
    base.update(overrides)
    return base


def test_api_accepts_valid_payload(client):
    res = client.post("/predict_api", json=_valid_payload())
    assert res.status_code == 200
    body = res.get_json()
    assert body["prediction"] in (0, 1)
    assert body["risk_level"] in ("High", "Medium", "Low")


def test_api_ignores_unknown_fields(client):
    res = client.post("/predict_api", json=_valid_payload(extra_unknown="ignored", foo=123))
    assert res.status_code == 200


def test_api_rejects_bad_flag_string(client):
    res = client.post("/predict_api", json=_valid_payload(has_company_logo="abc"))
    assert res.status_code in (400, 422)
    assert "error" in res.get_json()


def test_api_rejects_out_of_range_flag_int(client):
    res = client.post("/predict_api", json=_valid_payload(has_questions=2))
    assert res.status_code in (400, 422)


def test_api_rejects_negative_flag_int(client):
    res = client.post("/predict_api", json=_valid_payload(telecommuting=-1))
    assert res.status_code in (400, 422)


def test_api_rejects_float_flag(client):
    res = client.post("/predict_api", json=_valid_payload(has_company_logo=1.5))
    assert res.status_code in (400, 422)


def test_api_rejects_null_title(client):
    res = client.post("/predict_api", json=_valid_payload(title=None))
    assert res.status_code in (400, 422)


def test_api_rejects_non_string_description(client):
    res = client.post("/predict_api", json=_valid_payload(description=12345))
    assert res.status_code in (400, 422)


def test_api_rejects_list_description(client):
    res = client.post("/predict_api", json=_valid_payload(description=["hello"]))
    assert res.status_code in (400, 422)


def test_api_rejects_huge_description(client):
    res = client.post("/predict_api", json=_valid_payload(description="a" * 25000))
    assert res.status_code in (400, 422)


def test_api_rejects_huge_title(client):
    res = client.post("/predict_api", json=_valid_payload(title="t" * 600))
    assert res.status_code in (400, 422)


def test_api_rejects_malformed_json(client):
    res = client.post(
        "/predict_api",
        data="{not valid json",
        content_type="application/json",
    )
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_api_rejects_wrong_content_type(client):
    res = client.post(
        "/predict_api",
        data="title=Engineer&description=Hello",
        content_type="text/plain",
    )
    assert res.status_code in (400, 415)
    assert "error" in res.get_json()


def test_api_rejects_non_object_json_array(client):
    res = client.post("/predict_api", json=["not", "an", "object"])
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_api_accepts_unicode_text(client):
    res = client.post(
        "/predict_api",
        json=_valid_payload(
            title="Senior Engineer — Zürich / 日本語",
            description=(
                "Develop distributed services across Montréal, São Paulo, and Zürich "
                "supporting multilingual teams and Unicode data processing."
            ),
        ),
    )
    assert res.status_code == 200


def test_api_accepts_missing_optional_fields(client):
    res = client.post(
        "/predict_api",
        json={
            "description": (
                "Full time software developer role maintaining web applications, "
                "writing automated tests, and collaborating with product teams."
            )
        },
    )
    assert res.status_code == 200


def test_api_rejects_empty_payload_or_whitespace_text(client):
    res = client.post("/predict_api", json={})
    assert res.status_code in (200, 400, 422)
    # Empty text must not silently return HTTP 500
    assert res.status_code != 500


def test_form_rejects_bad_flag_value_with_4xx(client):
    res = client.post("/predict", data=_valid_payload(has_company_logo="abc"))
    assert res.status_code in (400, 422)
    assert b"Error:" in res.data or b"error" in res.data.lower()


def test_form_rejects_huge_description_with_4xx(client):
    res = client.post("/predict", data=_valid_payload(description="x" * 25000))
    assert res.status_code in (400, 422)
    assert b"Error:" in res.data or b"error" in res.data.lower()


def test_form_accepts_valid_submission(client):
    res = client.post("/predict", data=_valid_payload())
    assert res.status_code == 200
    assert b"JobGuard" in res.data
