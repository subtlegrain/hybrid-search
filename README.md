# Hybrid search from scratch

Keyword search and vector search built by hand, then combined and measured on 100,000 real documents.

## Where it stands

A ticked step is built and tested. The rest is the plan, with the test each step has to pass.

- [x] **BM25 keyword search.** Scores match the formula worked out by hand.
- [ ] **Exact vector search.** Finds the true nearest neighbours, as the answer key for the next step.
- [ ] **Fast vector index (HNSW).** Recall against the exact search is measured, with the speed gained.
- [ ] **Combined ranking.** Reciprocal Rank Fusion, tested by hand.
- [ ] **100,000 real documents.** A public set that comes with questions and correct answers.
- [ ] **Benchmark.** Recall@10, p50 and p95 for keyword, vector and hybrid, on named hardware.
- [ ] **Compare with a known library.** The same data through a standard BM25 library, with differences explained.
- [ ] **Save to disk.** The index loads without being rebuilt.

## Try it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python
```

```python
from hybrid_search.bm25 import BM25Index

index = BM25Index()
index.add("a", "Kathmandu is the capital of Nepal")
index.add("b", "Pokhara is a city by a lake")
print(index.search("capital city"))
```

## Read the code

Each code file has a page that explains what it does, in what order to read it, why it is built that way and where it falls short. A test fails if a page is missing.

| File | Explained in |
|---|---|
| `src/hybrid_search/bm25.py` | [docs/bm25.md](docs/bm25.md) |

## Limits

The index lives in memory and cannot delete documents yet. Embeddings will come from an existing model; the search is what is built by hand.
