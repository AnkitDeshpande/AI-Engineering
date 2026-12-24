from pydantic import BaseModel, Field


class ResumeInfo(BaseModel):
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    skills: list[str] = Field(default_factory=list)
    experience_years: float | None = None
    education: str | None = None


if __name__ == "__main__":
    print(ResumeInfo.model_json_schema())
