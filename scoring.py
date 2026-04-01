"""
openclaw-skeptical-retrieval: composite scoring reference implementation

This is a reference implementation of the decay-weighted, recall-aware
composite scoring formula. In an OpenClaw agent context, the model applies
this as a reasoning step — this Python code documents the exact math.

Usage:
    scores = score_results(raw_results, recall_stats, file_modified_dates)
    top = [r for r, s in scores if s > 0.25][:5]
"""

import math
import json
from datetime import datetime, date
from pathlib import Path
from typing import Optional


# --- Decay rate tiers ---
# Map memory file paths to their appropriate λ (decay rate)
# Half-life = ln(2) / λ

DECAY_TIERS = {
    # Stable facts — change rarely
    # Files: leo.md, infrastructure.md, clients.md, org.md
    "stable": 0.02,     # half-life ~35 days

    # Active project state — changes frequently
    # Files: wren.md, streams.md, deadlines.md, content-*.md
    "active": 0.05,     # half-life ~14 days

    # Session logs — rich context, needs time to be mined
    # Files: YYYY-MM-DD.md daily logs
    "session_log": 0.03,  # half-life ~23 days

    # Operational state — stales quickly
    # Files: open-items.md
    "ops": 0.08,        # half-life ~9 days
}


def get_lambda(file_path: str) -> float:
    """Map a memory file path to its decay rate λ."""
    name = Path(file_path).name

    # Daily logs: YYYY-MM-DD.md
    if len(name) == 13 and name.endswith(".md"):
        try:
            datetime.strptime(name[:10], "%Y-%m-%d")
            return DECAY_TIERS["session_log"]
        except ValueError:
            pass

    # Operational state
    if "open-items" in name:
        return DECAY_TIERS["ops"]

    # Active project state
    active_files = ["wren", "streams", "deadlines", "content-"]
    if any(k in name for k in active_files):
        return DECAY_TIERS["active"]

    # Default: stable facts
    return DECAY_TIERS["stable"]


def recency_weight(file_path: str, last_modified: date) -> float:
    """
    Compute exponential decay weight based on days since file was last modified.

    recency_weight = e^(−λ × days_since_update)

    Returns a value between 0.0 and 1.0.
    A file updated today returns 1.0.
    """
    λ = get_lambda(file_path)
    days_old = (date.today() - last_modified).days
    return math.exp(-λ * days_old)


def recall_weight(citation: str, recall_stats: dict) -> float:
    """
    Compute logarithmic recall boost based on how often a snippet has been used.

    recall_weight = 1 + log(1 + recall_count)

    Never recalled: 1.0 (neutral — no penalty, no boost)
    Recalled 1 time: ~1.69
    Recalled 5 times: ~2.79
    Recalled 10 times: ~3.40

    Logarithmic so frequently-recalled snippets get a nudge, not domination.
    """
    count = recall_stats.get("snippets", {}).get(citation, {}).get("recallCount", 0)
    return 1 + math.log(1 + count)


def composite_score(
    semantic_score: float,
    file_path: str,
    citation: str,
    last_modified: date,
    recall_stats: dict,
) -> float:
    """
    Compute composite retrieval score.

    composite = semantic_score × recency_weight × recall_weight
    """
    r = recency_weight(file_path, last_modified)
    rec = recall_weight(citation, recall_stats)
    return semantic_score * r * rec


def score_results(
    raw_results: list,
    recall_stats: dict,
    file_modified_dates: dict,
    threshold: float = 0.25,
    top_n: int = 5,
) -> list:
    """
    Score, filter, and rank memory_search results.

    Args:
        raw_results: list of dicts with keys: path, citation, score
        recall_stats: contents of recall-stats.json
        file_modified_dates: dict mapping file paths to date objects
        threshold: minimum composite score to include (default: 0.25 soft start)
        top_n: maximum results to return

    Returns:
        list of (result, composite_score) tuples, sorted descending
    """
    scored = []
    for result in raw_results:
        path = result["path"]
        citation = result.get("citation", f"{path}#L0")
        semantic = result["score"]
        modified = file_modified_dates.get(path, date.today())

        score = composite_score(semantic, path, citation, modified, recall_stats)
        if score >= threshold:
            scored.append((result, score))

    return sorted(scored, key=lambda x: x[1], reverse=True)[:top_n]


# --- Threshold guidance ---
#
# Phase 0-1 (no recall stats yet): use 0.25
#   Rationale: recall_weight defaults to 1.0 for all snippets, so you're
#   running on semantic × recency only. An aggressive threshold here causes
#   silent failures. Start soft.
#
# Phase 2+ (2+ weeks of recall data): tighten to 0.35
#   Rationale: recall_weight now provides real signal. The composite score is
#   doing all three jobs. Tighter threshold is meaningful and safe.

THRESHOLD_SOFT = 0.25   # Phase 0-1
THRESHOLD_TIGHT = 0.35  # Phase 2+


if __name__ == "__main__":
    # Example usage
    example_results = [
        {"path": "memory/infrastructure.md", "citation": "memory/infrastructure.md#L21", "score": 0.82},
        {"path": "memory/open-items.md", "citation": "memory/open-items.md#L5", "score": 0.75},
        {"path": "memory/2026-01-15.md", "citation": "memory/2026-01-15.md#L8", "score": 0.71},
    ]

    example_recall_stats = {
        "snippets": {
            "memory/infrastructure.md#L21": {"lastRecalled": "2026-04-01", "recallCount": 12},
            "memory/open-items.md#L5": {"lastRecalled": "2026-03-20", "recallCount": 1},
        },
        "lastUpdated": "2026-04-01T14:00:00Z"
    }

    example_modified_dates = {
        "memory/infrastructure.md": date(2026, 3, 28),
        "memory/open-items.md": date(2026, 3, 18),  # 14 days old
        "memory/2026-01-15.md": date(2026, 1, 15),  # 76 days old
    }

    results = score_results(example_results, example_recall_stats, example_modified_dates)

    print("Composite scoring results:")
    for result, score in results:
        print(f"  {result['citation']}: composite={score:.3f} (semantic={result['score']:.2f})")
