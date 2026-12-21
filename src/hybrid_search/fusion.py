"""Reciprocal Rank Fusion: turn several rankings into one."""

from collections import defaultdict
from collections.abc import Iterable

from hybrid_search.top import Hit


def fuse(rankings: Iterable[list[Hit]], k: int = 10, constant: int = 60) -> list[Hit]:
    """Each ranking gives a document 1 / (constant + its place). The totals decide."""
    totals: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for place, (number, _) in enumerate(ranking, 1):
            totals[number] += 1 / (constant + place)
    return sorted(totals.items(), key=lambda hit: (-hit[1], hit[0]))[:k]
