"""Request and response models for the API.

Pydantic validates every request before our code runs (bad input gets an automatic
422 error) and turns every response into JSON. They also generate the /docs page.
"""
from datetime import datetime
from typing import Literal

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
    require_approval: bool = Field(
        default=False,
        description=(
            "If true, the run pauses before the report is final and waits for a person to approve it "
            "or send feedback (see POST /threads/{id}/resume). Default: false."
        ),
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
    status: Literal["completed", "awaiting_approval"] = Field(
        default="completed",
        description=(
            "completed: the report is final and saved. awaiting_approval: `report` is only a DRAFT, "
            "the run is paused and nothing is saved yet; answer with POST /threads/{id}/resume."
        ),
    )
    message_id: int | None = Field(
        default=None, description="Id of the saved report message (null if saving failed or the run is paused)."
    )
    question: str
    report: str = Field(description="Markdown report with [n] citations and a Sources list.")
    sub_questions: list[str]
    sources: list[SourceOut]
    revision_count: int = Field(description="How many critic rounds ran (1 = accepted first time).")
    elapsed_seconds: float


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadyResponse(BaseModel):
    """Readiness (Day 13): can the API serve requests? Never contains secret values."""

    status: Literal["ready", "not_ready"]
    database: bool = Field(description="Can the API run a query on its database?")
    llm_key_set: bool = Field(description="Is GEMINI_API_KEY configured? (the key itself is never returned)")
    search_key_set: bool = Field(description="Is TAVILY_API_KEY configured?")


class ErrorResponse(BaseModel):
    detail: str


# ------------------------------------------------------------ approval (Day 9)
class ApprovalDecision(BaseModel):
    """A person's answer to a paused run."""

    approved: bool = Field(description="true: accept the draft as the final report. false: send it back to the writer.")
    feedback: str | None = Field(
        default=None,
        max_length=1000,
        description="Used when approved is false: what the writer should fix. Optional.",
    )

    @field_validator("feedback")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class RunStatus(BaseModel):
    thread_id: str
    status: Literal["idle", "awaiting_approval", "interrupted"] = Field(
        description=(
            "idle: nothing unfinished. awaiting_approval: paused, waiting for a decision. "
            "interrupted: stopped half-way (a failure or a restart); POST /threads/{id}/resume continues it."
        )
    )
    next: list[str] = Field(default=[], description="The step(s) that run next when the run continues.")
    # The fields below are only filled when status is not idle.
    question: str | None = None
    draft: str | None = Field(default=None, description="The current draft (empty if the writer has not run yet).")
    sources: list[SourceOut] = []
    revision_count: int | None = None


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


# ------------------------------------------------------------ memory (Day 10)
class MemoryOut(BaseModel):
    """One finding kept in long-term memory: a source that an earlier report cited."""

    id: int
    url: str
    title: str
    snippet: str = Field(description="The first characters of the saved passages.")
    question: str = Field(description="The research question that led to this finding.")
    thread_id: str | None = Field(description="The thread where it was found (deleting that thread deletes it).")
    created_at: datetime
    score: float | None = Field(
        default=None, description="Cosine similarity to the query (0-1). Only filled by /memories/search."
    )


class MemoriesCleared(BaseModel):
    deleted: int
