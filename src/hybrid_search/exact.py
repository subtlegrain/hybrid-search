"""Exact vector search: compare the query with every document. Slow, but always right."""

import numpy as np

from hybrid_search.top import Hit, top


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so a dot product is the cosine of the angle between two."""
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    lengths[lengths == 0] = 1  # leaves an all-zero vector as it is
    return np.asarray(vectors / lengths)


class ExactIndex:
    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = normalize(vectors)

    def search(self, query: np.ndarray, k: int = 10) -> list[Hit]:
        return top(self.vectors @ normalize(query), k)
