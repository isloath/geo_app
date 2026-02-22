"""Abstract interface for LLM providers."""

from __future__ import annotations

import abc
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMResponse:
    """Standardized response from any LLM provider."""

    text: str
    provider: str
    model_version: str
    response_time_ms: int


class BaseLLMProvider(abc.ABC):
    """Contract that every LLM provider must implement.

    To add a new provider:
    1. Subclass BaseLLMProvider.
    2. Implement `generate` and `provider_name` / `model_version`.
    3. Register it in `ai_visibility.llm.registry`.
    """

    @abc.abstractmethod
    async def generate(self, prompt: str) -> LLMResponse:
        """Send *prompt* to the model and return a standardized response."""
        ...

    @property
    @abc.abstractmethod
    def provider_name(self) -> str:
        """Short identifier, e.g. 'openai', 'anthropic'."""
        ...

    @property
    @abc.abstractmethod
    def model_version(self) -> str:
        """Exact model string used for the API call (for reproducibility)."""
        ...
