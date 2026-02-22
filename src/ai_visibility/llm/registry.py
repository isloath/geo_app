"""Provider registry — single place to resolve provider instances by name."""

from __future__ import annotations

from ai_visibility.core.config import settings
from ai_visibility.core.logging import get_logger
from ai_visibility.llm.base import BaseLLMProvider

logger = get_logger(__name__)

# Lazy-constructed cache
_providers: dict[str, BaseLLMProvider] = {}


def get_provider(name: str) -> BaseLLMProvider:
    """Return an initialised provider instance by name.

    Raises ValueError for unknown or unconfigured providers.
    """
    if name in _providers:
        return _providers[name]

    if name == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured")
        from ai_visibility.llm.openai_provider import OpenAIProvider

        _providers[name] = OpenAIProvider()
    elif name == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not configured")
        from ai_visibility.llm.anthropic_provider import AnthropicProvider

        _providers[name] = AnthropicProvider()
    elif name == "gemini":
        from ai_visibility.llm.gemini_provider import GeminiProvider

        _providers[name] = GeminiProvider()
    else:
        raise ValueError(f"Unknown LLM provider: {name!r}")

    logger.info("provider_initialized", provider=name)
    return _providers[name]


def get_active_providers() -> list[BaseLLMProvider]:
    """Return providers that have valid API keys configured."""
    active: list[BaseLLMProvider] = []
    for name in ("openai", "anthropic"):
        try:
            active.append(get_provider(name))
        except ValueError:
            logger.warning("provider_skipped", provider=name, reason="no api key")
    return active
