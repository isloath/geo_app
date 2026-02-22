"""Metrics engine — computes visibility metrics from parsed model runs.

All formulas are documented inline.  The engine works on in-memory data
structures so that it can be unit-tested without a database.

Terminology
───────────
- "run" = a single LLM invocation (one provider, one repetition)
- "prompt group" = all runs for a single prompt template across providers
  and repetitions

Metric definitions
──────────────────
1. Share of Voice (SoV)
   For each prompt group, brand_appeared = any(run.brand_mentioned for run in group).
   SoV = brand_appeared_groups / total_groups × 100

2. Mention Rate
   mention_rate = runs_with_brand / total_runs × 100

3. Average Rank
   avg_rank = mean(run.rank_position) for runs where rank is not None.
   Lower is better. Returns None when brand was never ranked.

4. Competitor Dominance
   For each competitor: dominance = competitor_mentions / total_runs × 100
   Returned as dict {name: score}.

5. Confidence Score
   Based on intra-prompt agreement across repetitions.
   For each prompt group, compute the fraction of runs that agree on
   brand_mentioned.  Confidence = mean(agreement fractions).
   Range 0.0 – 1.0.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from ai_visibility.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RunData:
    """Minimal run-level data needed for metric computation."""

    prompt_id: str
    provider: str
    run_index: int
    brand_mentioned: bool
    rank_position: int | None
    competitors_found: list[str]


@dataclass
class MetricsResult:
    """Computed metrics for one analysis."""

    share_of_voice: float = 0.0
    mention_rate: float = 0.0
    average_rank: float | None = None
    competitor_dominance: dict[str, float] = field(default_factory=dict)
    confidence_score: float = 0.0
    per_provider_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    prompt_confidence_scores: dict[str, float] = field(default_factory=dict)


def compute_metrics(runs: list[RunData], competitors: list[str]) -> MetricsResult:
    """Compute all visibility metrics from a list of individual runs.

    Args:
        runs: Flat list of per-run data across all prompts and providers.
        competitors: Canonical list of competitor names being tracked.

    Returns:
        MetricsResult with all fields populated.
    """
    if not runs:
        return MetricsResult()

    result = MetricsResult()
    total_runs = len(runs)

    # ── 1. Share of Voice ────────────────────────────────────────────────
    # Group runs by prompt_id. Brand "appeared" in a group if *any* run
    # in that group mentioned the brand.
    prompt_groups: dict[str, list[RunData]] = {}
    for r in runs:
        prompt_groups.setdefault(r.prompt_id, []).append(r)

    groups_with_brand = sum(
        1 for group in prompt_groups.values()
        if any(r.brand_mentioned for r in group)
    )
    result.share_of_voice = (groups_with_brand / len(prompt_groups)) * 100

    # ── 2. Mention Rate ──────────────────────────────────────────────────
    mentions = sum(1 for r in runs if r.brand_mentioned)
    result.mention_rate = (mentions / total_runs) * 100

    # ── 3. Average Rank ──────────────────────────────────────────────────
    ranks = [r.rank_position for r in runs if r.rank_position is not None]
    result.average_rank = statistics.mean(ranks) if ranks else None

    # ── 4. Competitor Dominance ──────────────────────────────────────────
    # dominance_score(c) = mentions_of_c / total_runs × 100
    comp_counts: dict[str, int] = {c: 0 for c in competitors}
    for r in runs:
        for c in r.competitors_found:
            if c in comp_counts:
                comp_counts[c] += 1
    result.competitor_dominance = {
        c: (count / total_runs) * 100 for c, count in comp_counts.items()
    }

    # ── 5. Confidence Score ──────────────────────────────────────────────
    # Per prompt group: agreement = max(yes_frac, no_frac) where
    # yes_frac = #mentioned / #runs, no_frac = 1 - yes_frac.
    # Overall confidence = mean of per-group agreement.
    agreements: list[float] = []
    for pid, group in prompt_groups.items():
        n = len(group)
        yes = sum(1 for r in group if r.brand_mentioned)
        yes_frac = yes / n
        agreement = max(yes_frac, 1 - yes_frac)
        agreements.append(agreement)
        result.prompt_confidence_scores[pid] = round(agreement, 4)

    result.confidence_score = statistics.mean(agreements) if agreements else 0.0

    # ── Per-provider breakdown ───────────────────────────────────────────
    provider_runs: dict[str, list[RunData]] = {}
    for r in runs:
        provider_runs.setdefault(r.provider, []).append(r)

    for prov, prov_run_list in provider_runs.items():
        prov_total = len(prov_run_list)
        prov_mentions = sum(1 for r in prov_run_list if r.brand_mentioned)
        prov_ranks = [r.rank_position for r in prov_run_list if r.rank_position is not None]
        result.per_provider_metrics[prov] = {
            "mention_rate": round((prov_mentions / prov_total) * 100, 2),
            "average_rank": round(statistics.mean(prov_ranks), 2) if prov_ranks else None,
            "total_runs": prov_total,
        }

    # Round top-level numbers
    result.share_of_voice = round(result.share_of_voice, 2)
    result.mention_rate = round(result.mention_rate, 2)
    if result.average_rank is not None:
        result.average_rank = round(result.average_rank, 2)
    result.confidence_score = round(result.confidence_score, 4)

    logger.info(
        "metrics_computed",
        sov=result.share_of_voice,
        mention_rate=result.mention_rate,
        avg_rank=result.average_rank,
        confidence=result.confidence_score,
    )
    return result
