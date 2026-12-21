from pathlib import Path

import numpy as np
import pytest

from hybrid_search.exact import ExactIndex
from hybrid_search.hnsw import HNSWIndex


def clustered(count: int, size: int = 32, clusters: int = 40, seed: int = 0) -> np.ndarray:
    """Groups with gaps between them, like real embeddings. Even noise would be too easy on us."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, size))
    return np.asarray(
        centres[rng.integers(0, clusters, count)] + rng.normal(size=(count, size)) / 4
    )


def build(vectors: np.ndarray) -> HNSWIndex:
    index = HNSWIndex(vectors.shape[1], ef_build=60)
    for vector in vectors:
        index.add(vector)
    return index


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, HNSWIndex]:
    vectors = clustered(3000)
    return vectors, build(vectors)


def share_found(index: HNSWIndex, vectors: np.ndarray, ef: int) -> float:
    exact = ExactIndex(vectors)
    found = 0
    for query in clustered(100, seed=0)[:100] + 0.05:
        right = {n for n, _ in exact.search(query)}
        found += len(right & {n for n, _ in index.search(query, ef=ef)})
    return found / 1000


def test_exact_scores_are_cosines() -> None:
    index = ExactIndex(np.array([[2.0, 0.0], [0.0, 5.0], [3.0, 3.0], [0.0, 0.0]]))
    hits = index.search(np.array([10.0, 0.0]), 2)
    assert [n for n, _ in hits] == [0, 2]
    assert [score for _, score in hits] == pytest.approx([1, 0.5**0.5])


def test_hnsw_finds_almost_everything_the_exact_search_does(
    data: tuple[np.ndarray, HNSWIndex],
) -> None:
    vectors, index = data
    assert share_found(index, vectors, ef=100) > 0.98
    assert share_found(index, vectors, ef=10) < share_found(index, vectors, ef=100)


def test_every_document_can_be_reached(data: tuple[np.ndarray, HNSWIndex]) -> None:
    vectors, index = data
    seen, waiting = {index.entry}, [index.entry]
    while waiting:
        for n in index._neighbours(waiting.pop(), 0).tolist():
            if n not in seen:
                seen.add(n)
                waiting.append(n)
    assert len(seen) == len(vectors)


def test_the_graph_keeps_its_limits(data: tuple[np.ndarray, HNSWIndex]) -> None:
    _, index = data
    assert len(index.upper) >= 2
    for layer in range(len(index.upper) + 1):
        for number in index.upper[layer - 1] if layer else range(index.count):
            links = index._neighbours(number, layer).tolist()
            assert len(set(links)) == len(links) <= (index.m if layer else 2 * index.m)
            assert number not in links
            assert all(n in index.upper[layer - 1] for n in links) if layer else True


def test_many_copies_of_one_document_do_not_hide_the_rest() -> None:
    vectors = np.vstack([np.tile(clustered(1), (300, 1)), clustered(300, seed=5)])
    index = build(vectors)
    assert all(index.search(vectors[n], 1)[0][0] == n for n in range(300, 600))
    assert {n for n, _ in index.search(vectors[0], 300)} == set(range(300))


def test_small_and_empty_indexes() -> None:
    index = HNSWIndex(3)
    assert index.search(np.ones(3)) == []
    index.add(np.array([1.0, 0, 0]))
    index.add(np.array([0, 1.0, 0]))
    assert [n for n, _ in index.search(np.array([0, 2.0, 0.1]), 10)] == [1, 0]


def test_save_load_and_keep_adding(tmp_path: Path) -> None:
    vectors = clustered(1500)
    index = build(vectors[:1000])
    index.save(tmp_path)
    loaded = HNSWIndex.load(tmp_path)
    queries = clustered(20, seed=9)
    assert all(loaded.search(q) == index.search(q) for q in queries)
    for vector in vectors[1000:]:
        loaded.add(vector)
    assert share_found(loaded, vectors, ef=100) > 0.98
