"""Celery application factory."""

from celery import Celery

from ai_visibility.core.config import settings

celery_app = Celery(
    "ai_visibility",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

# Auto-discover task modules
celery_app.autodiscover_tasks(["ai_visibility.tasks"])
