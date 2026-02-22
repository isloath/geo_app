"""Anthropic (Claude) provider implementation."""

from __future__ import annotations

import time

from anthropic import AsyncAnthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from ai_visibility.core.config import settings
from ai_visibility.core.logging import get_logger
from ai_visibility.llm.base import BaseLLMProvider, LLMResponse

logger = get_logger(__name__)


class AnthropicProvider(BaseLLMProvider):
    """Calls the Anthropic Messages API."""

    def __init__(self) -> None:
        self._client = AsyncAnthropic(
            api_key=settings.anthropic_api_key,
            timeout=settings.llm_timeout_seconds,
        )
        self._model = settings.anthropic_model

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def model_version(self) -> str:
        return self._model

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    async def generate(self, prompt: str) -> LLMResponse:
        """Send prompt to Anthropic and return standardized response."""
        logger.info("anthropic_generate", model=self._model, prompt_len=len(prompt))
        start = time.perf_counter()

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=2048,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        text = response.content[0].text if response.content else ""

        logger.info("anthropic_response", model=self._model, elapsed_ms=elapsed_ms, text_len=len(text))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model_version=self._model,
            response_time_ms=elapsed_ms,
        )
