"""Rule-based insight engine — generates actionable recommendations.

Design
──────
Each rule is a pure function that receives the metrics result and returns
an optional Insight.  Rules are evaluated in priority order; the top-N
(default 3) insights are returned.

This approach is intentionally simple, inspectable, and easy to extend.
Add new rules by writing a function and appending it to `_RULES`.
"""

from __future__ import annotations

from dataclasses import dataclass

from ai_visibility.core.logging import get_logger
from ai_visibility.metrics.engine import MetricsResult

logger = get_logger(__name__)


@dataclass
class Insight:
    """A single diagnostic insight / recommendation."""

    rule_id: str
    severity: str  # high | medium | low
    title: str
    description: str
    data: dict[str, object]


# ── Rule definitions ─────────────────────────────────────────────────────────

def _rule_visibility_gap(m: MetricsResult) -> Insight | None:
    """Brand SoV is below average competitor dominance."""
    if not m.competitor_dominance:
        return None
    avg_competitor = sum(m.competitor_dominance.values()) / len(m.competitor_dominance)
    if m.share_of_voice < avg_competitor:
        return Insight(
            rule_id="visibility_gap",
            severity="high",
            title="AI Visibility Gap Detected",
            description=(
                f"Your Share of Voice ({m.share_of_voice:.1f}%) is below the "
                f"average competitor visibility ({avg_competitor:.1f}%). "
                "Consider strengthening your brand's presence in AI training "
                "data sources: authoritative reviews, comparison articles, and "
                "documentation sites."
            ),
            data={
                "brand_sov": m.share_of_voice,
                "avg_competitor_visibility": round(avg_competitor, 2),
            },
        )
    return None


def _rule_category_weakness(m: MetricsResult) -> Insight | None:
    """Brand mention rate is very low — poor category recall."""
    if m.mention_rate < 30:
        return Insight(
            rule_id="category_weakness",
            severity="high",
            title="Weak Category Presence",
            description=(
                f"Your brand is mentioned in only {m.mention_rate:.1f}% of AI "
                "responses to high-intent queries. This suggests low recall by "
                "AI models in your category. Focus on building topical authority "
                "through expert content and third-party mentions."
            ),
            data={"mention_rate": m.mention_rate},
        )
    return None


def _rule_competitor_dominance(m: MetricsResult) -> Insight | None:
    """One competitor has significantly higher visibility."""
    if not m.competitor_dominance:
        return None
    top_comp = max(m.competitor_dominance, key=m.competitor_dominance.get)  # type: ignore[arg-type]
    top_score = m.competitor_dominance[top_comp]
    if top_score > m.mention_rate * 1.5 and top_score > 40:
        return Insight(
            rule_id="competitor_dominance",
            severity="medium",
            title=f"Competitor Dominance: {top_comp}",
            description=(
                f"{top_comp} appears in {top_score:.1f}% of AI responses, "
                f"significantly more than your brand ({m.mention_rate:.1f}%). "
                "Analyse their content strategy — reviews, integrations, and "
                "community mentions — and create differentiated content."
            ),
            data={
                "dominant_competitor": top_comp,
                "competitor_score": top_score,
                "brand_mention_rate": m.mention_rate,
            },
        )
    return None


def _rule_low_consensus(m: MetricsResult) -> Insight | None:
    """High variance across runs → models disagree."""
    if m.confidence_score < 0.7:
        return Insight(
            rule_id="low_model_consensus",
            severity="medium",
            title="Low Model Consensus",
            description=(
                f"Confidence score is {m.confidence_score:.2f} (below 0.70 "
                "threshold). AI models are inconsistent in whether they mention "
                "your brand. This often means your brand is on the 'edge' of "
                "model recall — small improvements in online authority could "
                "push you into consistent recommendations."
            ),
            data={"confidence_score": m.confidence_score},
        )
    return None


def _rule_poor_ranking(m: MetricsResult) -> Insight | None:
    """Brand appears but in low rank positions."""
    if m.average_rank is not None and m.average_rank > 3:
        return Insight(
            rule_id="poor_ranking",
            severity="medium",
            title="Low Average Ranking Position",
            description=(
                f"When your brand is listed, it averages position "
                f"{m.average_rank:.1f}. Top-3 placements drive significantly "
                "more user trust. Strengthen comparison content that highlights "
                "your key differentiators early."
            ),
            data={"average_rank": m.average_rank},
        )
    return None


def _rule_strong_visibility(m: MetricsResult) -> Insight | None:
    """Positive signal — brand is doing well."""
    if m.share_of_voice >= 70 and m.confidence_score >= 0.8:
        return Insight(
            rule_id="strong_visibility",
            severity="low",
            title="Strong AI Visibility",
            description=(
                f"Your brand has {m.share_of_voice:.1f}% Share of Voice with "
                f"high confidence ({m.confidence_score:.2f}). Continue "
                "maintaining authority content and monitor for changes."
            ),
            data={
                "share_of_voice": m.share_of_voice,
                "confidence_score": m.confidence_score,
            },
        )
    return None


# Ordered by priority (most actionable first).
_RULES = [
    _rule_visibility_gap,
    _rule_category_weakness,
    _rule_competitor_dominance,
    _rule_low_consensus,
    _rule_poor_ranking,
    _rule_strong_visibility,
]


def generate_insights(metrics: MetricsResult, max_insights: int = 3) -> list[Insight]:
    """Evaluate all rules and return top-N insights.

    Args:
        metrics: Computed metrics for the analysis run.
        max_insights: Maximum number of insights to return.

    Returns:
        List of Insight objects, ordered by severity.
    """
    insights: list[Insight] = []
    for rule_fn in _RULES:
        insight = rule_fn(metrics)
        if insight is not None:
            insights.append(insight)

    # Sort: high > medium > low
    severity_order = {"high": 0, "medium": 1, "low": 2}
    insights.sort(key=lambda i: severity_order.get(i.severity, 99))

    selected = insights[:max_insights]
    logger.info("insights_generated", count=len(selected), total_rules_fired=len(insights))
    return selected
