"""Pick the best few scores out of many."""

import numpy as np

Hit = tuple[int, float]  # document number, score


def top(scores: np.ndarray, k: int) -> list[Hit]:
    """The k highest scores, best first. Equal scores keep the lower document number first."""
    k = min(k, len(scores))
    if k <= 0:
        return []
    # Sorting everything to keep ten is wasted work. This finds the k-th best score, and then
    # only documents at least that good are sorted.
    limit = np.partition(scores, len(scores) - k)[len(scores) - k]
    good = np.flatnonzero(scores >= limit)
    order = good[np.argsort(-scores[good], kind="stable")[:k]]
    return [(int(n), float(scores[n])) for n in order]
