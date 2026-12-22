"""Pydantic input validation schema for Fraudulent Job Posting Classifier."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class JobPostingInput(BaseModel):
    """Validated input schema shared by /predict (form) and /predict_api (JSON)."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    title: str = Field(default="", max_length=500)
    description: str = Field(default="", max_length=20000)
    requirements: str = Field(default="", max_length=10000)
    company_profile: str = Field(default="", max_length=10000)
    benefits: str = Field(default="", max_length=5000)

    employment_type: str = Field(default="Unknown", max_length=100)
    required_experience: str = Field(default="Unknown", max_length=100)
    required_education: str = Field(default="Unknown", max_length=100)
    industry: str = Field(default="Unknown", max_length=200)
    function: str = Field(default="Unknown", max_length=200)

    has_company_logo: int = Field(default=0)
    has_questions: int = Field(default=0)
    telecommuting: int = Field(default=0)

    @field_validator("has_company_logo", "has_questions", "telecommuting", mode="before")
    @classmethod
    def validate_binary_flag(cls, value: Any) -> int:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int) and value in (0, 1):
            return value
        if isinstance(value, str) and value.strip() in {"0", "1"}:
            return int(value.strip())
        raise ValueError("Must be a binary flag (0 or 1).")

    @field_validator(
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function",
        mode="after",
    )
    @classmethod
    def default_blank_categorical(cls, value: str) -> str:
        return value if value else "Unknown"

    def combined_text(self) -> str:
        return " ".join(
            [
                self.title,
                self.description,
                self.requirements,
                self.company_profile,
                self.benefits,
            ]
        ).strip()

    def to_feature_row(self) -> dict[str, Any]:
        return {
            "text_all": self.combined_text(),
            "employment_type": self.employment_type,
            "required_experience": self.required_experience,
            "required_education": self.required_education,
            "industry": self.industry,
            "function": self.function,
            "has_company_logo": self.has_company_logo,
            "has_questions": self.has_questions,
            "telecommuting": self.telecommuting,
            "desc_len": len(self.description),
            "req_len": len(self.requirements),
            "profile_len": len(self.company_profile),
            "benefits_len": len(self.benefits),
        }


def format_validation_errors(exc: Exception) -> list[dict[str, Any]]:
    """Return compact JSON-safe error entries without echoing huge raw inputs."""
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return [{"msg": str(exc)}]
    out = []
    for err in errors():
        loc = ".".join(str(p) for p in err.get("loc", ()))
        out.append({"field": loc, "message": err.get("msg", "Invalid value")})
    return out
