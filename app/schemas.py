"""API response models."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    backend: str
    ready: bool
    version: str


class ErrorResponse(BaseModel):
    error: str
    code: str
