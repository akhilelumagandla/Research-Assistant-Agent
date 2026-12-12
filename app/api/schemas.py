"""Request and response models for the API.

Pydantic validates every request before our code runs (bad input gets an automatic
422 error) and turns every response into JSON. They also generate the /docs page.
"""
from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=500,
        description="The research question to investigate.",
        examples=["What is the difference between bagging and boosting?"],
    )
    thread_id: str | None = Field(
        default=None,
        max_length=64,
        description="Continue this thread. Leave empty to start a new one (its id comes back in the response).",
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
    thread_id: str = Field(description="The thread this question and report were saved to.")
    message_id: int | None = Field(default=None, description="Id of the saved report message (null if saving failed).")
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


# ---------------------------------------------------------------- threads (Day 8)
class ThreadCreate(BaseModel):
    title: str | None = Field(default=None, max_length=120, description="Optional. Defaults to the first question.")

    @field_validator("title")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class ThreadUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def _strip_and_check(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("title must not be blank")
        return value


class ThreadOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int


class MessageOut(BaseModel):
    id: int
    role: str = Field(description='"user" (the question) or "assistant" (the report)')
    content: str
    created_at: datetime
    # The fields below are only filled for assistant messages.
    sub_questions: list[str] = []
    sources: list[SourceOut] = []
    revision_count: int | None = None
    elapsed_seconds: float | None = None


class ThreadDetail(ThreadOut):
    messages: list[MessageOut]
