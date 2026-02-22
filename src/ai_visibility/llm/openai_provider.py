"""OpenAI provider implementation."""

from __future__ import annotations

import time

from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from ai_visibility.core.config import settings
from ai_visibility.core.logging import get_logger
from ai_visibility.llm.base import BaseLLMProvider, LLMResponse

logger = get_logger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """Calls the OpenAI Chat Completions API."""

    def __init__(self) -> None:
        self._client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.llm_timeout_seconds,
        )
        self._model = settings.openai_model

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_version(self) -> str:
        return self._model

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    async def generate(self, prompt: str) -> LLMResponse:
        """Send prompt to OpenAI and return standardized response."""
        logger.info("openai_generate", model=self._model, prompt_len=len(prompt))
        start = time.perf_counter()

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,  # maximize determinism for reproducibility
            max_tokens=2048,
        )

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        text = response.choices[0].message.content or ""

        logger.info("openai_response", model=self._model, elapsed_ms=elapsed_ms, text_len=len(text))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model_version=self._model,
            response_time_ms=elapsed_ms,
        )
