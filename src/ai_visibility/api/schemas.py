"""Pydantic v2 schemas for API request / response validation."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ── Request schemas ──────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    """POST /analyze request body."""

    brand: str = Field(..., min_length=1, max_length=255, description="Target brand name")
    domain: str = Field(..., min_length=1, max_length=255, description="Brand's primary domain")
    competitors: list[str] = Field(
        ..., min_length=1, max_length=20, description="List of competitor names"
    )
    category: str = Field(..., min_length=1, max_length=255, description="Product category")
    runs_per_prompt: int = Field(default=3, ge=1, le=10, description="Repetitions per prompt")


# ── Response schemas ─────────────────────────────────────────────────────────

class AnalyzeResponse(BaseModel):
    """POST /analyze response — the created analysis job."""

    analysis_run_id: uuid.UUID
    project_id: uuid.UUID
    status: str
    message: str


class ModelRunDetail(BaseModel):
    """Single LLM invocation result."""

    id: uuid.UUID
    provider: str
    model_version: str
    run_index: int
    brand_mentioned: bool
    rank_position: int | None
    competitors_found: list[str]
    cited_urls: list[str]
    response_time_ms: int | None
    error: str | None
    created_at: datetime


class PromptResultDetail(BaseModel):
    """Results for one prompt across all model runs."""

    id: uuid.UUID
    prompt_text: str
    prompt_category: str
    confidence_score: float | None
    model_runs: list[ModelRunDetail]


class MetricsDetail(BaseModel):
    """Aggregated metrics."""

    share_of_voice: float
    mention_rate: float
    average_rank: float | None
    competitor_dominance: dict[str, float]
    confidence_score: float
    per_provider_metrics: dict[str, Any]


class RecommendationDetail(BaseModel):
    """A single insight / recommendation."""

    rule_id: str
    severity: str
    title: str
    description: str
    data: dict[str, Any]


class ProjectDetail(BaseModel):
    """Project summary."""

    id: uuid.UUID
    brand: str
    domain: str
    competitors: list[str]
    category: str


class AnalysisResultResponse(BaseModel):
    """GET /analysis/{id} — full analysis result."""

    analysis_run_id: uuid.UUID
    status: str
    started_at: datetime | None
    completed_at: datetime | None
    error_message: str | None
    project: ProjectDetail
    metrics: MetricsDetail | None = None
    recommendations: list[RecommendationDetail] = []
    prompt_results: list[PromptResultDetail] = []


class HealthResponse(BaseModel):
    """GET /health response."""

    status: str
    version: str
    providers: list[str]
