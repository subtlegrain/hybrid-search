"""The whole search engine: keywords and vectors together."""

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from hybrid_search.bm25 import BM25Index
from hybrid_search.fusion import fuse
from hybrid_search.hnsw import HNSWIndex

VERSION = 1


class HybridIndex:
    def __init__(self, vector_size: int) -> None:
        self.ids: list[str] = []
        self.words = BM25Index()
        self.vectors = HNSWIndex(vector_size)
        self._known: set[str] = set()

    def add(self, doc_id: str, text: str, vector: Sequence[float] | np.ndarray) -> None:
        if doc_id in self._known:
            raise ValueError(f"{doc_id} is already in the index")
        vector = np.asarray(vector, dtype=np.float32)
        # Checked before anything is stored, so a bad vector cannot leave the halves out of step.
        if vector.shape != (self.vectors.size,) or not np.isfinite(vector).all():
            raise ValueError(f"{doc_id} needs a vector of {self.vectors.size} ordinary numbers")
        self._known.add(doc_id)
        self.ids.append(doc_id)
        self.words.add(text)
        self.vectors.add(vector)

    def search(
        self, text: str, vector: Sequence[float] | np.ndarray, k: int = 10, depth: int = 100
    ) -> list[tuple[str, float]]:
        """Take the best `depth` from each kind of search, combine them, and return the best k."""
        depth = max(depth, k)
        by_words = self.words.search(text, depth)
        by_vector = self.vectors.search(np.asarray(vector), depth, ef=depth)
        return [(self.ids[n], score) for n, score in fuse([by_words, by_vector], k)]

    def save(self, folder: Path) -> None:
        """Write to a new folder. It appears under its name only when it is complete."""
        if folder.exists():
            raise FileExistsError(f"{folder} already exists")
        unfinished = folder.with_name(folder.name + ".unfinished")
        shutil.rmtree(unfinished, ignore_errors=True)
        unfinished.mkdir(parents=True)
        (unfinished / "ids.json").write_text(json.dumps({"version": VERSION, "ids": self.ids}))
        self.words.save(unfinished)
        self.vectors.save(unfinished)
        unfinished.rename(folder)

    @classmethod
    def load(cls, folder: Path) -> "HybridIndex":
        about = json.loads((folder / "ids.json").read_text())
        if about["version"] != VERSION:
            raise ValueError(f"{folder} was saved by another version; build the index again")
        vectors = HNSWIndex.load(folder)
        index = cls(vectors.size)
        index.ids, index._known = about["ids"], set(about["ids"])
        index.words, index.vectors = BM25Index.load(folder), vectors
        return index
