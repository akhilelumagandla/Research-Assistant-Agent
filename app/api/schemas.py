"""Request and response models for the API.

Pydantic validates every request before our code runs (bad input gets an automatic
422 error) and turns every response into JSON. They also generate the /docs page.
"""
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=500,
        description="The research question to investigate.",
        examples=["What is the difference between bagging and boosting?"],
    )

    @field_validator("question")
    @classmethod
    def _strip_and_check(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("question must contain at least 3 non-space characters")
        return value


class SourceOut(BaseModel):
    """A cited source. The extracted passages stay internal and are not returned."""

    id: int
    title: str
    url: str


class ChatResponse(BaseModel):
    question: str
    report: str = Field(description="Markdown report with [n] citations and a Sources list.")
    sub_questions: list[str]
    sources: list[SourceOut]
    revision_count: int = Field(description="How many critic rounds ran (1 = accepted first time).")
    elapsed_seconds: float


class HealthResponse(BaseModel):
    status: str
    version: str


class ErrorResponse(BaseModel):
    detail: str
