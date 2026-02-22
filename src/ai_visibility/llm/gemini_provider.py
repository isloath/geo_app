"""Google Gemini provider stub.

This module provides the interface so that Gemini can be wired in later
without changing the rest of the system.
"""

from __future__ import annotations

from ai_visibility.llm.base import BaseLLMProvider, LLMResponse


class GeminiProvider(BaseLLMProvider):
    """Stub — raises NotImplementedError until a real SDK client is added."""

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_version(self) -> str:
        return "gemini-pro"

    async def generate(self, prompt: str) -> LLMResponse:
        raise NotImplementedError(
            "GeminiProvider is not yet implemented. "
            "Add the google-generativeai SDK and fill in this method."
        )
