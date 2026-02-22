"""FastAPI route definitions."""

from __future__ import annotations

import asyncio
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_visibility.api.schemas import (
    AnalysisResultResponse,
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
    MetricsDetail,
    ModelRunDetail,
    ProjectDetail,
    PromptResultDetail,
    RecommendationDetail,
)
from ai_visibility.core.config import settings
from ai_visibility.core.logging import get_logger
from ai_visibility.db.models import (
    AnalysisRun,
    Project,
)
from ai_visibility.db.session import get_db
from ai_visibility.llm.registry import get_active_providers
from ai_visibility.tasks.analysis import run_analysis_async

logger = get_logger(__name__)

router = APIRouter()


# ── POST /analyze ────────────────────────────────────────────────────────────

@router.post("/analyze", response_model=AnalyzeResponse, status_code=202)
async def create_analysis(
    body: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> AnalyzeResponse:
    """Create a new analysis job.

    The job runs asynchronously via FastAPI BackgroundTasks (or Celery in
    production).  Returns immediately with the analysis run ID so the
    client can poll GET /analysis/{id}.
    """
    # Upsert project (find existing or create)
    stmt = select(Project).where(
        Project.brand == body.brand,
        Project.domain == body.domain,
        Project.category == body.category,
    )
    result = await db.execute(stmt)
    project = result.scalar_one_or_none()

    if project is None:
        project = Project(
            brand=body.brand,
            domain=body.domain,
            competitors=body.competitors,
            category=body.category,
        )
        db.add(project)
        await db.flush()
    else:
        # Update competitors list if it changed
        project.competitors = body.competitors
        await db.flush()

    # Create analysis run
    analysis_run = AnalysisRun(
        project_id=project.id,
        status="pending",
        runs_per_prompt=body.runs_per_prompt,
    )
    db.add(analysis_run)
    await db.flush()

    run_id = analysis_run.id
    await db.commit()

    # Dispatch background job
    # In production with Celery available, use:
    #   run_analysis_task.delay(str(run_id))
    # For MVP, use FastAPI BackgroundTasks:
    background_tasks.add_task(_run_in_background, run_id)

    logger.info("analysis_created", run_id=str(run_id), brand=body.brand)

    return AnalyzeResponse(
        analysis_run_id=run_id,
        project_id=project.id,
        status="pending",
        message="Analysis job created. Poll GET /analysis/{id} for results.",
    )


async def _run_in_background(run_id: uuid.UUID) -> None:
    """Wrapper to run the async analysis in a background task."""
    try:
        await run_analysis_async(run_id)
    except Exception as exc:
        logger.error("background_analysis_failed", run_id=str(run_id), error=str(exc))


# ── GET /analysis/{id} ──────────────────────────────────────────────────────

@router.get("/analysis/{analysis_id}", response_model=AnalysisResultResponse)
async def get_analysis(
    analysis_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> AnalysisResultResponse:
    """Return full structured results for an analysis run.

    Returns 404 if the run doesn't exist, or partial results if still running.
    """
    run = await db.get(AnalysisRun, analysis_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Analysis run not found")

    project = await db.get(Project, run.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")

    # Build project detail
    project_detail = ProjectDetail(
        id=project.id,
        brand=project.brand,
        domain=project.domain,
        competitors=list(project.competitors),
        category=project.category,
    )

    # Build metrics detail
    metrics_detail: MetricsDetail | None = None
    if run.metrics is not None:
        m = run.metrics
        metrics_detail = MetricsDetail(
            share_of_voice=m.share_of_voice,
            mention_rate=m.mention_rate,
            average_rank=m.average_rank,
            competitor_dominance=m.competitor_dominance,
            confidence_score=m.confidence_score,
            per_provider_metrics=m.per_provider_metrics,
        )

    # Build recommendations
    recommendations = [
        RecommendationDetail(
            rule_id=r.rule_id,
            severity=r.severity,
            title=r.title,
            description=r.description,
            data=r.data,
        )
        for r in (run.recommendations or [])
    ]

    # Build prompt results with model runs
    prompt_results: list[PromptResultDetail] = []
    for pr in (run.prompt_results or []):
        model_runs = [
            ModelRunDetail(
                id=mr.id,
                provider=mr.provider,
                model_version=mr.model_version,
                run_index=mr.run_index,
                brand_mentioned=mr.brand_mentioned,
                rank_position=mr.rank_position,
                competitors_found=list(mr.competitors_found),
                cited_urls=list(mr.cited_urls),
                response_time_ms=mr.response_time_ms,
                error=mr.error,
                created_at=mr.created_at,
            )
            for mr in (pr.model_runs or [])
        ]
        prompt_results.append(
            PromptResultDetail(
                id=pr.id,
                prompt_text=pr.prompt_text,
                prompt_category=pr.prompt_category,
                confidence_score=pr.confidence_score,
                model_runs=model_runs,
            )
        )

    return AnalysisResultResponse(
        analysis_run_id=run.id,
        status=run.status,
        started_at=run.started_at,
        completed_at=run.completed_at,
        error_message=run.error_message,
        project=project_detail,
        metrics=metrics_detail,
        recommendations=recommendations,
        prompt_results=prompt_results,
    )


# ── GET /health ──────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Basic health check — confirms the service is up and which providers are active."""
    active = []
    try:
        active = [p.provider_name for p in get_active_providers()]
    except Exception:
        pass

    return HealthResponse(
        status="ok",
        version="0.1.0",
        providers=active,
    )
