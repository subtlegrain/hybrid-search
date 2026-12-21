"""Compare keyword, vector and hybrid search on real documents. Run prepare.py first.

uv run --group bench python benchmarks/bench.py fiqa
"""

import sys
import time
from collections import defaultdict
from collections.abc import Callable

import numpy as np
from prepare import DATA, read

from hybrid_search.exact import ExactIndex
from hybrid_search.fusion import fuse
from hybrid_search.index import HybridIndex
from hybrid_search.metrics import ndcg, recall
from hybrid_search.top import Hit

Search = Callable[[str, np.ndarray], list[Hit]]


def judgements(name: str) -> dict[str, dict[str, int]]:
    """For each question, the documents people judged, and how relevant each one is."""
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for line in (DATA / name / "qrels" / "test.tsv").read_text().splitlines()[1:]:
        query, doc, grade = line.split("\t")
        out[query][doc] = int(grade)
    return {q: docs for q, docs in out.items() if any(g > 0 for g in docs.values())}


def build(name: str) -> HybridIndex:
    folder = DATA / name / "index"
    if folder.exists():
        start = time.perf_counter()
        index = HybridIndex.load(folder)
        print(f"Loaded from disk in {time.perf_counter() - start:.1f} s")
        return index
    ids, texts = read(name, "corpus")
    vectors = np.load(DATA / name / "corpus.npy")
    index, start = HybridIndex(vectors.shape[1]), time.perf_counter()
    for i, (doc_id, text) in enumerate(zip(ids, texts, strict=True)):
        index.add(doc_id, text, vectors[i])
        if i % 20_000 == 0:
            print(f"{i:,} added, {time.perf_counter() - start:.0f} s", flush=True)
    print(f"Built in {time.perf_counter() - start:.0f} s")
    index.save(folder)
    return index


def interval(differences: np.ndarray) -> str:
    """Where the true average difference probably is: 95% of 10,000 random redraws land here."""
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(differences), (10_000, len(differences)))
    low, high = np.percentile(differences[picks].mean(axis=1), [2.5, 97.5])
    return f"{differences.mean():+.3f} ({low:+.3f} to {high:+.3f})"


def main(name: str) -> None:
    index = build(name)
    judged = judgements(name)
    query_ids, texts = read(name, "queries")
    vectors = dict(zip(query_ids, np.load(DATA / name / "queries.npy"), strict=True))
    questions = [(q, t) for q, t in zip(query_ids, texts, strict=True) if q in judged]
    exact = ExactIndex(index.vectors.vectors[: index.vectors.count])

    def by_words(text: str, vector: np.ndarray) -> list[Hit]:
        return index.words.search(text, 100)

    def by_vector(text: str, vector: np.ndarray) -> list[Hit]:
        return index.vectors.search(vector, 100, ef=100)

    searches: dict[str, Search] = {
        "Keyword (BM25)": by_words,
        "Vector, exact": lambda text, vector: exact.search(vector, 100),
        "Vector, HNSW": by_vector,
        "Hybrid": lambda text, vector: fuse([by_words(text, vector), by_vector(text, vector)], 100),
    }
    print(f"\n{name}: {len(index.ids):,} documents, {len(questions)} questions\n")
    print("| Search | nDCG@10 | Recall@10 | Recall@100 | p50 | p95 |\n|---|---|---|---|---|---|")
    quality: dict[str, np.ndarray] = {}
    for label, search in searches.items():
        rows, times = [], []
        for query, text in questions[:20]:  # a warm-up that is not counted
            search(text, vectors[query])
        for query, text in questions:
            start = time.perf_counter()
            hits = search(text, vectors[query])
            times.append((time.perf_counter() - start) * 1000)
            ranked, right = [index.ids[n] for n, _ in hits], judged[query]
            rows.append(
                (ndcg(ranked, right, 10), recall(ranked, right, 10), recall(ranked, right, 100))
            )
        quality[label] = np.array(rows)[:, 0]
        a, b, c = np.mean(rows, axis=0)
        p50, p95 = np.percentile(times, [50, 95])
        print(
            f"| {label} | {a:.3f} | {b:.3f} | {c:.3f} | {p50:.1f} ms | {p95:.1f} ms |", flush=True
        )
    print("\nHybrid nDCG@10 minus the others, with the range it probably lies in:\n")
    for label in ("Keyword (BM25)", "Vector, exact"):
        print(f"- {label}: {interval(quality['Hybrid'] - quality[label])}")

    print("\n| HNSW `ef` | Same top 10 as the exact search | p50 |\n|---|---|---|")
    sample = [vectors[q] for q, _ in questions[:300]]
    right_answers = [{n for n, _ in exact.search(v, 10)} for v in sample]
    for ef in (10, 20, 50, 100, 200, 400):
        found, times = 0, []
        for vector, right_answer in zip(sample, right_answers, strict=True):
            start = time.perf_counter()
            hits = index.vectors.search(vector, 10, ef=ef)
            times.append((time.perf_counter() - start) * 1000)
            found += len(right_answer & {n for n, _ in hits})
        print(f"| {ef} | {found / len(sample) / 10:.1%} | {np.median(times):.1f} ms |", flush=True)
    print(f"\nCopies kept out of the graph: {sum(map(len, index.vectors.copies.values())):,}")


def against_library(name: str) -> None:
    """The same words and settings through bm25s, a well-known library."""
    import bm25s

    from hybrid_search.bm25 import tokenize

    _, texts = read(name, "corpus")
    index = build(name).words
    library = bm25s.BM25(method="lucene", k1=index.k1, b=index.b)
    start = time.perf_counter()
    library.index([tokenize(t) for t in texts], show_progress=False)
    print(f"bm25s built its index in {time.perf_counter() - start:.0f} s")
    judged = judgements(name)
    same, total, worst, ours, theirs = 0, 0, 0.0, [], []
    for query, text in zip(*read(name, "queries"), strict=True):
        if query not in judged:
            continue
        start = time.perf_counter()
        mine = index.search(text, 10)
        ours.append(time.perf_counter() - start)
        start = time.perf_counter()
        numbers, scores = library.retrieve(
            [sorted(set(tokenize(text)))], k=10, show_progress=False, n_threads=1
        )
        theirs.append(time.perf_counter() - start)
        # Lucene leaves out a constant (k1 + 1) that does not change the order.
        their = scores[0] * (index.k1 + 1)
        for (_, a), b in zip(mine, their.tolist(), strict=False):
            worst = max(worst, abs(a - b) / max(a, 1e-9))
        same += len({n for n, _ in mine} & set(numbers[0].tolist()))
        total += len(mine)
    print(
        f"Same documents in the top 10: {same / total:.2%}. Largest score difference: {worst:.1e}"
    )
    print(f"p50: {np.median(ours) * 1000:.1f} ms here, {np.median(theirs) * 1000:.1f} ms in bm25s")


if __name__ == "__main__":
    if "--library" in sys.argv:
        against_library(sys.argv[1])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "fiqa")
