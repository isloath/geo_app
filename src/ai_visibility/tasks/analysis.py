"""Analysis job orchestration.

This module contains two execution paths:
1. Celery task (for production with Redis).
2. Async runner function (for development / when Celery is unavailable).

Both paths call the same core `_execute_analysis` async function.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_visibility.core.config import settings
from ai_visibility.core.logging import get_logger
from ai_visibility.db.models import (
    AnalysisMetrics,
    AnalysisRun,
    ModelRun,
    Project,
    PromptResult,
    Recommendation,
)
from ai_visibility.db.session import async_session_factory
from ai_visibility.insights.engine import generate_insights
from ai_visibility.llm.base import BaseLLMProvider, LLMResponse
from ai_visibility.llm.registry import get_active_providers
from ai_visibility.metrics.engine import MetricsResult, RunData, compute_metrics
from ai_visibility.parsing.parser import ParsedResponse, parse_response
from ai_visibility.prompts.library import PromptTemplate, get_prompts_for_category, render_prompt
from ai_visibility.tasks.celery_app import celery_app

logger = get_logger(__name__)


# ── Celery task ──────────────────────────────────────────────────────────────

@celery_app.task(name="run_analysis", bind=True, max_retries=1)
def run_analysis_task(self, analysis_run_id: str) -> dict:  # type: ignore[type-arg]
    """Celery entry-point — wraps the async runner."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = asyncio.new_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    return loop.run_until_complete(_execute_analysis(uuid.UUID(analysis_run_id)))


# ── Async runner (usable without Celery) ─────────────────────────────────────

async def run_analysis_async(analysis_run_id: uuid.UUID) -> dict:
    """Directly awaitable analysis runner for development / testing."""
    return await _execute_analysis(analysis_run_id)


# ── Core orchestration ───────────────────────────────────────────────────────

async def _execute_analysis(analysis_run_id: uuid.UUID) -> dict:
    """Run the full analysis pipeline for a given AnalysisRun.

    Steps:
      1. Load project + analysis_run from DB
      2. Load prompt templates for the project category
      3. For each prompt × provider × repetition: call LLM, parse, store
      4. Compute aggregate metrics
      5. Generate insights / recommendations
      6. Persist everything and mark run as completed
    """
    logger.info("analysis_started", run_id=str(analysis_run_id))

    async with async_session_factory() as session:
        # Load analysis run + project
        run = await session.get(AnalysisRun, analysis_run_id)
        if run is None:
            raise ValueError(f"AnalysisRun {analysis_run_id} not found")

        project = await session.get(Project, run.project_id)
        if project is None:
            raise ValueError(f"Project {run.project_id} not found")

        # Mark as running
        run.status = "running"
        run.started_at = datetime.now(timezone.utc)
        await session.commit()

        try:
            result = await _run_pipeline(session, run, project)
            run.status = "completed"
            run.completed_at = datetime.now(timezone.utc)
            await session.commit()
            logger.info("analysis_completed", run_id=str(analysis_run_id))
            return result
        except Exception as exc:
            run.status = "failed"
            run.error_message = str(exc)[:2000]
            run.completed_at = datetime.now(timezone.utc)
            await session.commit()
            logger.error("analysis_failed", run_id=str(analysis_run_id), error=str(exc))
            raise


async def _run_pipeline(
    session: AsyncSession,
    analysis_run: AnalysisRun,
    project: Project,
) -> dict:
    """Execute the analysis pipeline — prompt execution, parsing, metrics."""
    providers = get_active_providers()
    if not providers:
        raise RuntimeError("No LLM providers configured. Set API keys in .env")

    templates = get_prompts_for_category(project.category)
    if not templates:
        raise RuntimeError(f"No prompt templates found for category: {project.category}")

    runs_per_prompt = analysis_run.runs_per_prompt
    all_run_data: list[RunData] = []

    # ── Step 1-3: Execute prompts ────────────────────────────────────────
    for template in templates:
        prompt_text = render_prompt(template, project.brand, project.category, project.domain)

        prompt_result = PromptResult(
            analysis_run_id=analysis_run.id,
            prompt_template=template.template,
            prompt_text=prompt_text,
            prompt_category=template.intent,
        )
        session.add(prompt_result)
        await session.flush()  # get the ID

        prompt_run_data: list[RunData] = []

        for provider in providers:
            for run_idx in range(runs_per_prompt):
                model_run, run_datum = await _execute_single_run(
                    provider=provider,
                    prompt_text=prompt_text,
                    prompt_result_id=prompt_result.id,
                    prompt_id=template.id,
                    run_index=run_idx,
                    brand=project.brand,
                    competitors=list(project.competitors),
                    domain=project.domain,
                )
                session.add(model_run)
                if run_datum is not None:
                    prompt_run_data.append(run_datum)

        # Compute per-prompt confidence
        if prompt_run_data:
            n = len(prompt_run_data)
            yes = sum(1 for r in prompt_run_data if r.brand_mentioned)
            prompt_result.confidence_score = round(max(yes / n, 1 - yes / n), 4)

        all_run_data.extend(prompt_run_data)

    await session.flush()

    # ── Step 4-5: Metrics ────────────────────────────────────────────────
    metrics_result = compute_metrics(all_run_data, list(project.competitors))

    analysis_metrics = AnalysisMetrics(
        analysis_run_id=analysis_run.id,
        share_of_voice=metrics_result.share_of_voice,
        mention_rate=metrics_result.mention_rate,
        average_rank=metrics_result.average_rank,
        competitor_dominance=metrics_result.competitor_dominance,
        confidence_score=metrics_result.confidence_score,
        per_provider_metrics=metrics_result.per_provider_metrics,
        raw_data={
            "prompt_confidence_scores": metrics_result.prompt_confidence_scores,
            "total_runs": len(all_run_data),
            "total_prompts": len(templates),
            "providers_used": [p.provider_name for p in providers],
        },
    )
    session.add(analysis_metrics)

    # ── Step 6: Insights ─────────────────────────────────────────────────
    insights = generate_insights(metrics_result)
    for insight in insights:
        rec = Recommendation(
            analysis_run_id=analysis_run.id,
            rule_id=insight.rule_id,
            severity=insight.severity,
            title=insight.title,
            description=insight.description,
            data=insight.data,  # type: ignore[arg-type]
        )
        session.add(rec)

    await session.flush()

    return {
        "status": "completed",
        "metrics": {
            "share_of_voice": metrics_result.share_of_voice,
            "mention_rate": metrics_result.mention_rate,
            "average_rank": metrics_result.average_rank,
            "confidence_score": metrics_result.confidence_score,
        },
        "insights_count": len(insights),
    }


async def _execute_single_run(
    provider: BaseLLMProvider,
    prompt_text: str,
    prompt_result_id: uuid.UUID,
    prompt_id: str,
    run_index: int,
    brand: str,
    competitors: list[str],
    domain: str,
) -> tuple[ModelRun, RunData | None]:
    """Call one provider once, parse, and return the ORM object + RunData."""
    error: str | None = None
    raw_text = ""
    parsed: ParsedResponse | None = None
    response_time_ms: int | None = None

    try:
        llm_resp: LLMResponse = await provider.generate(prompt_text)
        raw_text = llm_resp.text
        response_time_ms = llm_resp.response_time_ms

        parsed = parse_response(
            text=raw_text,
            brand=brand,
            competitors=competitors,
            domain=domain,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "llm_run_error",
            provider=provider.provider_name,
            prompt_id=prompt_id,
            run_index=run_index,
            error=error,
        )

    model_run = ModelRun(
        prompt_result_id=prompt_result_id,
        provider=provider.provider_name,
        model_version=provider.model_version,
        run_index=run_index,
        raw_response=raw_text,
        parsed_response=_parsed_to_dict(parsed) if parsed else None,
        brand_mentioned=parsed.brand_mentioned if parsed else False,
        rank_position=parsed.rank_position if parsed else None,
        competitors_found=parsed.competitors_found if parsed else [],
        cited_urls=parsed.cited_urls if parsed else [],
        response_time_ms=response_time_ms,
        error=error,
    )

    run_datum: RunData | None = None
    if parsed is not None:
        run_datum = RunData(
            prompt_id=prompt_id,
            provider=provider.provider_name,
            run_index=run_index,
            brand_mentioned=parsed.brand_mentioned,
            rank_position=parsed.rank_position,
            competitors_found=parsed.competitors_found,
        )

    return model_run, run_datum


def _parsed_to_dict(p: ParsedResponse) -> dict:
    """Convert ParsedResponse to a JSON-serializable dict for JSONB storage."""
    return {
        "brand_mentioned": p.brand_mentioned,
        "rank_position": p.rank_position,
        "competitors_found": p.competitors_found,
        "cited_urls": p.cited_urls,
        "ranked_items": p.ranked_items,
    }
