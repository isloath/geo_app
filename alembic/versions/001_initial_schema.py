"""Initial schema — all core tables.

Revision ID: 001
Revises: None
Create Date: 2025-01-01 00:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ── projects ─────────────────────────────────────────────────────
    op.create_table(
        "projects",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("brand", sa.String(255), nullable=False, index=True),
        sa.Column("domain", sa.String(255), nullable=False),
        sa.Column("competitors", postgresql.ARRAY(sa.String), nullable=False, server_default="{}"),
        sa.Column("category", sa.String(255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # ── analysis_runs ────────────────────────────────────────────────
    op.create_table(
        "analysis_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "project_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("status", sa.String(32), nullable=False, server_default="pending"),
        sa.Column("runs_per_prompt", sa.Integer, nullable=False, server_default="3"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # ── prompt_results ───────────────────────────────────────────────
    op.create_table(
        "prompt_results",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "analysis_run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("analysis_runs.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("prompt_template", sa.Text, nullable=False),
        sa.Column("prompt_text", sa.Text, nullable=False),
        sa.Column("prompt_category", sa.String(255), nullable=False),
        sa.Column("confidence_score", sa.Float, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # ── model_runs ───────────────────────────────────────────────────
    op.create_table(
        "model_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "prompt_result_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("prompt_results.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("provider", sa.String(64), nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
        sa.Column("run_index", sa.Integer, nullable=False),
        sa.Column("raw_response", sa.Text, nullable=False),
        sa.Column("parsed_response", postgresql.JSONB, nullable=True),
        sa.Column("brand_mentioned", sa.Boolean, nullable=False, server_default="false"),
        sa.Column("rank_position", sa.Integer, nullable=True),
        sa.Column(
            "competitors_found", postgresql.ARRAY(sa.String), nullable=False, server_default="{}"
        ),
        sa.Column("cited_urls", postgresql.ARRAY(sa.String), nullable=False, server_default="{}"),
        sa.Column("response_time_ms", sa.Integer, nullable=True),
        sa.Column("error", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # ── analysis_metrics ─────────────────────────────────────────────
    op.create_table(
        "analysis_metrics",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "analysis_run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("analysis_runs.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
            index=True,
        ),
        sa.Column("share_of_voice", sa.Float, nullable=False, server_default="0"),
        sa.Column("mention_rate", sa.Float, nullable=False, server_default="0"),
        sa.Column("average_rank", sa.Float, nullable=True),
        sa.Column("competitor_dominance", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("confidence_score", sa.Float, nullable=False, server_default="0"),
        sa.Column("per_provider_metrics", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("raw_data", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # ── recommendations ──────────────────────────────────────────────
    op.create_table(
        "recommendations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "analysis_run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("analysis_runs.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("rule_id", sa.String(128), nullable=False),
        sa.Column("severity", sa.String(32), nullable=False),
        sa.Column("title", sa.String(512), nullable=False),
        sa.Column("description", sa.Text, nullable=False),
        sa.Column("data", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("recommendations")
    op.drop_table("analysis_metrics")
    op.drop_table("model_runs")
    op.drop_table("prompt_results")
    op.drop_table("analysis_runs")
    op.drop_table("projects")
