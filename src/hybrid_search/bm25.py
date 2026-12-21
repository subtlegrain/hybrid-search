"""Keyword search: an inverted index with BM25 ranking."""

import heapq
import math
import re
from collections import Counter, defaultdict

# \w alone cuts Devanagari words at their vowel signs: it would turn one Nepali word into three
# letters. The two ranges cover the script but leave out the danda, its full stop.
WORD = re.compile(r"[\w\u0900-\u0963\u0966-\u097F]+")


def tokenize(text: str) -> list[str]:
    return WORD.findall(text.lower())


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1  # how fast repeating a word stops helping
        self.b = b  # how much long documents are held back: 0 is not at all, 1 is fully
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)  # word: (doc, count)
        self.ids: list[str] = []
        self.lengths: list[int] = []
        self._known: set[str] = set()

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._known:
            raise ValueError(f"{doc_id} is already in the index")
        self._known.add(doc_id)
        words = tokenize(text)
        number = len(self.ids)  # a small number in the postings, not the full id
        self.ids.append(doc_id)
        self.lengths.append(len(words))
        for word, count in Counter(words).items():
            self.postings[word].append((number, count))

    def idf(self, word: str) -> float:
        """Rare words are worth more. The 1 inside the log keeps this above zero."""
        n = len(self.postings.get(word, ()))
        return math.log(1 + (len(self.ids) - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        average = sum(self.lengths) / len(self.lengths) or 1.0
        scores: dict[int, float] = defaultdict(float)
        # Only documents that contain a query word are ever touched. That is the whole trick.
        for word in set(tokenize(query)):
            weight = self.idf(word)
            for doc, count in self.postings.get(word, ()):
                length = 1 - self.b + self.b * self.lengths[doc] / average
                scores[doc] += weight * count * (self.k1 + 1) / (count + self.k1 * length)
        best = heapq.nsmallest(k, scores.items(), key=lambda s: (-s[1], s[0]))
        return [(self.ids[doc], score) for doc, score in best]
