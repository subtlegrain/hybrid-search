"""Keyword search: an inverted index with BM25 ranking."""

import math
import re
from array import array
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from hybrid_search.top import Hit, top

# \w alone cuts Devanagari words at their vowel signs: it would turn one Nepali word into three
# letters. The two ranges cover the script but leave out the danda, its full stop.
WORD = re.compile(r"[\w\u0900-\u0963\u0966-\u097F]+")


def tokenize(text: str) -> list[str]:
    return WORD.findall(text.lower())


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1  # how fast repeating a word stops helping
        self.b = b  # how much long documents are held back: 0 is not at all, 1 is fully
        # For each word, which documents have it and how often. Arrays of plain 4-byte numbers:
        # as Python objects, the same lists would need about ten times the memory.
        self.docs: dict[str, array[int]] = {}
        self.counts: dict[str, array[int]] = {}
        self.lengths = array("I")
        self._norms: np.ndarray | None = None

    def add(self, text: str) -> int:
        """Add a document and return its number: 0 for the first, then 1, and so on."""
        words = tokenize(text)
        number = len(self.lengths)
        self.lengths.append(len(words))
        for word, count in Counter(words).items():
            if word not in self.docs:
                self.docs[word], self.counts[word] = array("I"), array("I")
            self.docs[word].append(number)
            self.counts[word].append(count)
        self._norms = None
        return number

    def idf(self, word: str) -> float:
        """Rare words are worth more. The 1 inside the log keeps this above zero."""
        n = len(self.docs.get(word, ()))
        return math.log(1 + (len(self.lengths) - n + 0.5) / (n + 0.5))

    def _length_norms(self) -> np.ndarray:
        if self._norms is None:  # the average changes with every document, so work it out late
            lengths = np.array(self.lengths, dtype=np.float32)
            average = float(lengths.mean()) or 1.0
            self._norms = self.k1 * (1 - self.b + self.b * lengths / average)
        return self._norms

    def search(self, query: str, k: int = 10) -> list[Hit]:
        words = sorted(set(tokenize(query)) & self.docs.keys())
        if not words:
            return []
        norms = self._length_norms()
        scores = np.zeros(len(self.lengths), dtype=np.float32)
        # Only documents that contain a query word are ever scored. That is the whole trick.
        for word in words:
            docs = np.frombuffer(self.docs[word], dtype=np.uint32)
            counts = np.frombuffer(self.counts[word], dtype=np.uint32).astype(np.float32)
            scores[docs] += self.idf(word) * (self.k1 + 1) * counts / (counts + norms[docs])
        return [hit for hit in top(scores, k) if hit[1] > 0]

    def save(self, folder: Path) -> None:
        words = sorted(self.docs)
        (folder / "words.txt").write_text("\n".join(words))
        np.savez(
            folder / "bm25.npz",
            settings=np.array([self.k1, self.b]),
            lengths=np.array(self.lengths, dtype=np.uint32),
            sizes=np.array([len(self.docs[w]) for w in words], dtype=np.uint32),
            docs=_join(self.docs[w] for w in words),
            counts=_join(self.counts[w] for w in words),
        )

    @classmethod
    def load(cls, folder: Path) -> "BM25Index":
        with np.load(folder / "bm25.npz") as data:
            index = cls(*data["settings"].tolist())
            index.lengths.frombytes(data["lengths"].tobytes())
            ends = np.cumsum(data["sizes"], dtype=np.int64).tolist()
            docs, counts = data["docs"], data["counts"]
        text = (folder / "words.txt").read_text()
        start = 0
        for word, end in zip(text.split("\n") if text else [], ends, strict=True):
            index.docs[word] = array("I", docs[start:end].tobytes())
            index.counts[word] = array("I", counts[start:end].tobytes())
            start = end
        return index


def _join(lists: "Iterable[array[int]]") -> np.ndarray:
    parts = [np.frombuffer(part, dtype=np.uint32) for part in lists]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint32)
