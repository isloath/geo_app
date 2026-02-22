"""Database models for the AI Visibility Platform.

Schema overview
───────────────
Project            1 ── ∞  AnalysisRun
AnalysisRun        1 ── ∞  PromptResult
PromptResult       1 ── ∞  ModelRun         (one per provider × repetition)
AnalysisRun        1 ── 1  AnalysisMetrics
AnalysisRun        1 ── ∞  Recommendation
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ai_visibility.db.base import Base


class Project(Base):
    """A tracked brand / product."""

    __tablename__ = "projects"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    brand: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    domain: Mapped[str] = mapped_column(String(255), nullable=False)
    competitors: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False, default=list)
    category: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    analysis_runs: Mapped[list[AnalysisRun]] = relationship(back_populates="project", lazy="selectin")


class AnalysisRun(Base):
    """One end-to-end analysis execution for a project."""

    __tablename__ = "analysis_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending"
    )  # pending | running | completed | failed
    runs_per_prompt: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    project: Mapped[Project] = relationship(back_populates="analysis_runs", lazy="selectin")
    prompt_results: Mapped[list[PromptResult]] = relationship(
        back_populates="analysis_run", lazy="selectin", cascade="all, delete-orphan"
    )
    metrics: Mapped[AnalysisMetrics | None] = relationship(
        back_populates="analysis_run", uselist=False, lazy="selectin", cascade="all, delete-orphan"
    )
    recommendations: Mapped[list[Recommendation]] = relationship(
        back_populates="analysis_run", lazy="selectin", cascade="all, delete-orphan"
    )


class PromptResult(Base):
    """Results aggregated per prompt template across all model runs."""

    __tablename__ = "prompt_results"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    analysis_run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    prompt_template: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_category: Mapped[str] = mapped_column(String(255), nullable=False)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    analysis_run: Mapped[AnalysisRun] = relationship(back_populates="prompt_results")
    model_runs: Mapped[list[ModelRun]] = relationship(
        back_populates="prompt_result", lazy="selectin", cascade="all, delete-orphan"
    )


class ModelRun(Base):
    """A single LLM invocation — one provider, one repetition of a prompt."""

    __tablename__ = "model_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_result_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("prompt_results.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)  # openai | anthropic | gemini
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    run_index: Mapped[int] = mapped_column(Integer, nullable=False)  # 0-based repetition index
    raw_response: Mapped[str] = mapped_column(Text, nullable=False)
    parsed_response: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=True)
    brand_mentioned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    rank_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    competitors_found: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False, default=list)
    cited_urls: Mapped[list[str]] = mapped_column(ARRAY(String), nullable=False, default=list)
    response_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    prompt_result: Mapped[PromptResult] = relationship(back_populates="model_runs")


class AnalysisMetrics(Base):
    """Aggregated metrics for an analysis run.

    Metric formulas
    ───────────────
    share_of_voice:
        (prompts where brand mentioned) / (total prompts) × 100
        Computed per-provider, then averaged.

    mention_rate:
        (model runs where brand mentioned) / (total model runs) × 100

    average_rank:
        mean(rank_position) across runs where rank is not null.
        Lower is better. null if brand never ranked.

    competitor_dominance:
        For each competitor: mention_count / total_runs.
        Stored as JSON {competitor: score}.

    confidence_score:
        Based on inter-run agreement. High variance → low confidence.
        Range 0.0–1.0.
    """

    __tablename__ = "analysis_metrics"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    analysis_run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    share_of_voice: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    mention_rate: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    average_rank: Mapped[float | None] = mapped_column(Float, nullable=True)
    competitor_dominance: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    per_provider_metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    raw_data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    analysis_run: Mapped[AnalysisRun] = relationship(back_populates="metrics")


class Recommendation(Base):
    """An actionable insight generated from the analysis."""

    __tablename__ = "recommendations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    analysis_run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    rule_id: Mapped[str] = mapped_column(String(128), nullable=False)
    severity: Mapped[str] = mapped_column(String(32), nullable=False)  # high | medium | low
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    analysis_run: Mapped[AnalysisRun] = relationship(back_populates="recommendations")
