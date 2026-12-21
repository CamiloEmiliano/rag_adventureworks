"""Typed API and domain contracts for the Text-to-SQL pipeline."""

import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRoute(StrEnum):
    """Supported request execution routes."""

    ANALYTICS = "ANALYTICS"
    GENERAL = "GENERAL"


class ChatTurn(BaseModel):
    """One validated conversational history entry."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class QueryPayload(BaseModel):
    """Public API request contract."""

    prompt: str = Field(..., min_length=5, max_length=600)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    history: list[dict[str, str]] | None = Field(default_factory=list)


class StandardResponse(BaseModel):
    """Public API response contract."""

    query_id: str
    session_id: str
    status: str
    route: str
    payload: dict


class GeneratedSql(BaseModel):
    """SQL generated for a validated analytics request."""

    sql: str = Field(min_length=1)
    attempt: int = Field(default=1, ge=1)
    auto_corrected: bool = False


class SqlValidationOutcome(BaseModel):
    """Result of schema and semantic SQL validation."""

    valid: bool
    errors: list[str] = Field(default_factory=list)


class SqlExecutionResult(BaseModel):
    """Normalized database execution result for downstream formatting."""

    columns: list[str]
    rows: list[dict[str, Any]]
    total_records: int = Field(ge=0)
