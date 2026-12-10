"""Pydantic schemas for the RAG service API."""

from typing import Any

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Response model for the ``POST /upload`` endpoint."""

    filename: str
    chunks_added: int = Field(ge=0)


class AskRequest(BaseModel):
    """Request model for the ``POST /ask`` endpoint."""

    question: str = Field(min_length=1, max_length=1024)


class AskResponse(BaseModel):
    """Response model for the ``POST /ask`` endpoint."""

    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
