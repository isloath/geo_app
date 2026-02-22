"""Response parser — converts free-text LLM output into structured data.

Strategy
────────
1. Try to extract a ranked list via regex patterns (numbered lists, bullet
   lists).
2. Scan for brand mention (case-insensitive, whole-word).
3. Detect competitor mentions.
4. Extract cited URLs / domains.
5. Determine rank position of the target brand if a list was found.

The parser is intentionally rule-based and inspectable.  No LLM re-invocation
is needed for most responses.  A fallback "fix JSON" path exists but is only
used if the prompt explicitly asked for JSON output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from ai_visibility.core.logging import get_logger

logger = get_logger(__name__)

# ── Regex patterns ───────────────────────────────────────────────────────────

# Matches lines like "1. ProductName — description" or "1) ProductName: ..."
_NUMBERED_ITEM_RE = re.compile(
    r"^\s*(\d+)[.)]\s+\**([^:\-—\n*]+)\**",  # group1=rank, group2=name
    re.MULTILINE,
)

# Matches markdown headers like "### 1. ProductName"
_HEADER_ITEM_RE = re.compile(
    r"^#{1,4}\s*(\d+)[.)]\s+\**([^:\-—\n*]+)\**",
    re.MULTILINE,
)

# URL pattern (simplified but sufficient)
_URL_RE = re.compile(r"https?://[^\s)<>\"]+")


@dataclass
class ParsedResponse:
    """Structured representation of a single LLM response."""

    brand_mentioned: bool = False
    rank_position: int | None = None
    competitors_found: list[str] = field(default_factory=list)
    cited_urls: list[str] = field(default_factory=list)
    ranked_items: list[str] = field(default_factory=list)
    raw_text: str = ""


def parse_response(
    text: str,
    brand: str,
    competitors: list[str],
    domain: str,
) -> ParsedResponse:
    """Parse a single LLM response text into structured data.

    Args:
        text: Raw LLM output.
        brand: Target brand name to detect.
        competitors: List of competitor names to look for.
        domain: Target brand's domain for citation matching.

    Returns:
        ParsedResponse with all extracted fields populated.
    """
    result = ParsedResponse(raw_text=text)

    # 1. Brand detection (case-insensitive, word-boundary)
    brand_pattern = re.compile(rf"\b{re.escape(brand)}\b", re.IGNORECASE)
    result.brand_mentioned = bool(brand_pattern.search(text))

    # 2. Extract ranked list
    ranked_items = _extract_ranked_list(text)
    result.ranked_items = ranked_items

    # 3. Brand rank position
    if ranked_items and result.brand_mentioned:
        result.rank_position = _find_brand_rank(ranked_items, brand)

    # 4. Competitor detection
    for comp in competitors:
        comp_pattern = re.compile(rf"\b{re.escape(comp)}\b", re.IGNORECASE)
        if comp_pattern.search(text):
            result.competitors_found.append(comp)

    # 5. Extract cited URLs / domains
    result.cited_urls = _extract_urls(text, domain)

    logger.debug(
        "parsed_response",
        brand_mentioned=result.brand_mentioned,
        rank=result.rank_position,
        competitors_count=len(result.competitors_found),
        urls_count=len(result.cited_urls),
    )
    return result


def _extract_ranked_list(text: str) -> list[str]:
    """Pull an ordered list of item names from the response.

    Tries numbered lists first, then falls back to markdown headers.
    Returns item names in rank order.
    """
    # Try numbered items (1. Foo, 2. Bar, …)
    matches = _NUMBERED_ITEM_RE.findall(text)
    if len(matches) >= 2:
        # Sort by the rank number, deduplicate
        sorted_matches = sorted(matches, key=lambda m: int(m[0]))
        return [name.strip() for _, name in sorted_matches]

    # Try header-based items (### 1. Foo)
    matches = _HEADER_ITEM_RE.findall(text)
    if len(matches) >= 2:
        sorted_matches = sorted(matches, key=lambda m: int(m[0]))
        return [name.strip() for _, name in sorted_matches]

    return []


def _find_brand_rank(ranked_items: list[str], brand: str) -> int | None:
    """Return 1-based rank of the brand in the list, or None."""
    brand_lower = brand.lower()
    for idx, item in enumerate(ranked_items, start=1):
        if brand_lower in item.lower():
            return idx
    return None


def _extract_urls(text: str, target_domain: str) -> list[str]:
    """Extract unique URLs from the text.

    Also normalises the target domain so we can later check if the brand's
    own site was cited.
    """
    urls = _URL_RE.findall(text)
    seen: set[str] = set()
    unique: list[str] = []
    for url in urls:
        # Strip trailing punctuation that regex might have captured
        url = url.rstrip(".,;:!?)")
        if url not in seen:
            seen.add(url)
            unique.append(url)
    return unique


def extract_domain(url: str) -> str:
    """Return the bare domain from a URL (no www prefix)."""
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if host.startswith("www."):
        host = host[4:]
    return host.lower()
