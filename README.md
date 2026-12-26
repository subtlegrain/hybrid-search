# Hybrid search from scratch

Keyword search and vector search built by hand, then combined and measured on 229,000 real documents.

**Measured on 171,332 research papers and 57,638 finance answers.** Combining both kinds of search was better on the papers and slightly worse on the finance questions. [The numbers, and why](docs/benchmarks.md).

| nDCG@10, higher is better | Research papers | Finance answers |
|---|---|---|
| Keyword | 0.581 | 0.237 |
| Vector | 0.472 | **0.369** |
| Hybrid | **0.647** | 0.347 |

## How it works

```
             -> keyword search (BM25, inverted index) -> best 100 -+
question ----|                                                     |-> combine by place -> best 10
             -> vector search (HNSW graph) ----------> best 100 -+
```

## Where it stands

Every step of the first plan is built and tested.

- [x] **BM25 keyword search.** Scores match the formula worked out by hand.
- [x] **Exact vector search.** Always right, and the answer key for the next step.
- [x] **Fast vector index (HNSW).** Finds 99% of what the exact search finds, 6 times faster on 171,332 papers.
- [x] **Combined ranking.** Reciprocal Rank Fusion, tested by hand.
- [x] **More than 100,000 real documents.** With questions, and answers judged by people.
- [x] **Benchmark.** Quality, p50 and p95 for keyword, vector and hybrid.
- [x] **Compare with a known library.** The same results as `bm25s`, apart from one tie.
- [x] **Save to disk.** 171,332 papers load in under a second.

## Try it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python
```

```python
from hybrid_search.index import HybridIndex

# Real vectors come from an embedding model. These tiny ones only show the idea.
index = HybridIndex(vector_size=2)
index.add("a", "error code E1234 in the printer", [1, 0])
index.add("b", "the machine will not put ink on paper", [0.9, 0.1])
index.add("c", "a recipe for soup", [0, 1])

print(index.search("E1234", [1, 0], k=2))
```

## Read the code

Each code file has a page that explains what it does, in what order to read it, why it is built that way and where it falls short. A test fails if a page is missing.

| File | Explained in |
|---|---|
| `bm25.py`, keyword search | [docs/bm25.md](docs/bm25.md) |
| `exact.py`, vector search that checks everything | [docs/exact.md](docs/exact.md) |
| `hnsw.py`, fast vector search | [docs/hnsw.md](docs/hnsw.md) |
| `fusion.py`, combines two rankings | [docs/fusion.md](docs/fusion.md) |
| `index.py`, the whole engine | [docs/index.md](docs/index.md) |
| `top.py`, picks the best few scores | [docs/top.md](docs/top.md) |
| `metrics.py`, measures quality | [docs/metrics.md](docs/metrics.md) |

## Limits

- The index has to fit in memory, and it uses one thread.
- Documents cannot be changed or deleted. Build the index again instead.
- The embedding model is not from scratch. The search is.
- It is written to be read. A library in C++ is much faster.
