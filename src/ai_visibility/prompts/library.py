"""Deterministic prompt templates for high-intent AI queries.

Each template is a Python format-string with placeholders:
    {brand}    – the target brand name
    {category} – product / service category
    {domain}   – the brand's domain (for citation checks)

Templates are grouped by *query intent*. The intent tags drive the metrics
engine: e.g. "best_in_category" prompts test direct ranking, while
"comparison" prompts test head-to-head awareness.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplate:
    """A single prompt template with metadata."""

    id: str
    intent: str  # best_in_category | comparison | recommendation | informational
    template: str
    category: str  # "general" matches all categories; otherwise exact match


# ── Built-in prompt library ──────────────────────────────────────────────────
# Extend this list to cover more verticals.  The system loads templates whose
# category is "general" OR matches the analysis category.

PROMPT_TEMPLATES: list[PromptTemplate] = [
    # ── Best-in-category ─────────────────────────────────────────────────
    PromptTemplate(
        id="best_general_1",
        intent="best_in_category",
        category="general",
        template=(
            "What are the best {category} tools available right now? "
            "Please list your top recommendations with brief explanations."
        ),
    ),
    PromptTemplate(
        id="best_general_2",
        intent="best_in_category",
        category="general",
        template=(
            "I'm looking for the top {category} solutions for a mid-sized business. "
            "Can you rank the best options?"
        ),
    ),
    PromptTemplate(
        id="best_general_3",
        intent="best_in_category",
        category="general",
        template=(
            "Which {category} platforms do you recommend in 2025? "
            "Please give a ranked list with pros and cons."
        ),
    ),
    # ── Comparison ───────────────────────────────────────────────────────
    PromptTemplate(
        id="compare_general_1",
        intent="comparison",
        category="general",
        template=(
            "Compare the leading {category} products. "
            "Which one would you recommend and why?"
        ),
    ),
    PromptTemplate(
        id="compare_general_2",
        intent="comparison",
        category="general",
        template=(
            "What are the differences between the top {category} platforms? "
            "Help me choose the right one for my team."
        ),
    ),
    # ── Recommendation ───────────────────────────────────────────────────
    PromptTemplate(
        id="rec_general_1",
        intent="recommendation",
        category="general",
        template=(
            "I need a {category} solution. What do you suggest? "
            "My priorities are reliability, ease of use, and value for money."
        ),
    ),
    PromptTemplate(
        id="rec_general_2",
        intent="recommendation",
        category="general",
        template=(
            "My company is evaluating {category} tools. "
            "Can you recommend the best option and explain your reasoning?"
        ),
    ),
    # ── Informational ────────────────────────────────────────────────────
    PromptTemplate(
        id="info_general_1",
        intent="informational",
        category="general",
        template=(
            "Tell me about {brand} and how it compares to other {category} products."
        ),
    ),
    PromptTemplate(
        id="info_general_2",
        intent="informational",
        category="general",
        template=(
            "What do people say about {brand}? Is it a good {category} solution?"
        ),
    ),
]


def get_prompts_for_category(category: str) -> list[PromptTemplate]:
    """Return templates that apply to the given category.

    Includes all 'general' templates plus any that match the exact category.
    """
    return [
        t for t in PROMPT_TEMPLATES
        if t.category == "general" or t.category.lower() == category.lower()
    ]


def render_prompt(template: PromptTemplate, brand: str, category: str, domain: str) -> str:
    """Fill placeholders and return the final prompt string."""
    return template.template.format(brand=brand, category=category, domain=domain)
