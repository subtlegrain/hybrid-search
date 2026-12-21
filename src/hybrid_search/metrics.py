"""Measure how good a ranking is, when people have already marked the right answers."""

import math
from collections.abc import Mapping, Sequence


def recall(ranked: Sequence[str], judged: Mapping[str, int], k: int) -> float:
    """Of all the relevant documents, how many are in the first k?"""
    relevant = {doc for doc, grade in judged.items() if grade > 0}
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def ndcg(ranked: Sequence[str], judged: Mapping[str, int], k: int) -> float:
    """Like recall, but a better document counts more, and so does a higher place. 1 is perfect."""

    def gain(grades: Sequence[int]) -> float:
        return sum(grade / math.log2(place + 1) for place, grade in enumerate(grades[:k], 1))

    ideal = gain(sorted((g for g in judged.values() if g > 0), reverse=True))
    return gain([max(0, judged.get(doc, 0)) for doc in ranked]) / ideal if ideal else 0.0
