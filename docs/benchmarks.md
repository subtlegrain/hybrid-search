# Benchmarks

Measured on a MacBook with an Apple M1 and 8 GB of memory, one search at a time.

```bash
uv run --group bench python benchmarks/prepare.py        # download and embed, about 20 minutes
uv run --group bench python benchmarks/bench.py trec-covid
uv run --group bench python benchmarks/bench.py fiqa
uv run --group bench python benchmarks/bench.py fiqa --library
```

## The documents

Both collections come from the BEIR benchmark, with questions and answers judged by people. All documents are used, not a sample.

- **TREC-COVID:** 171,332 research papers and 50 questions.
- **FiQA:** 57,638 answers about money and 648 questions.

The vectors come from `all-MiniLM-L6-v2`, a small model. BEIR also has a popular set of Wikipedia questions, Natural Questions. It is not used here because the model was trained on it, which would flatter vector search. The model did see other scientific papers in training, so some overlap with TREC-COVID is possible.

## Results

### TREC-COVID

| Search | nDCG@10 | Recall@10 | Recall@100 | p50 | p95 |
|---|---|---|---|---|---|
| Keyword (BM25) | 0.581 | 0.016 | 0.097 | 3.9 ms | 5.6 ms |
| Vector, exact | 0.472 | 0.013 | 0.086 | 6.9 ms | 7.3 ms |
| Vector, HNSW | 0.471 | 0.013 | 0.085 | 1.1 ms | 1.3 ms |
| Hybrid | 0.647 | 0.017 | 0.106 | 5.1 ms | 6.5 ms |

### FiQA

| Search | nDCG@10 | Recall@10 | Recall@100 | p50 | p95 |
|---|---|---|---|---|---|
| Keyword (BM25) | 0.237 | 0.300 | 0.509 | 1.3 ms | 2.0 ms |
| Vector, exact | 0.369 | 0.441 | 0.706 | 2.6 ms | 3.4 ms |
| Vector, HNSW | 0.363 | 0.434 | 0.702 | 1.3 ms | 1.5 ms |
| Hybrid | 0.347 | 0.429 | 0.694 | 2.6 ms | 3.6 ms |

Times leave out turning the question into a vector. [metrics.md](metrics.md) explains the scores. Recall looks tiny for TREC-COVID because a question there has almost 500 relevant papers, and only ten can be in the top ten.

## What the numbers say

**Hybrid is not always better.** The usual advice is to combine both. Here it won on one collection and lost on the other:

| Hybrid nDCG@10 minus | TREC-COVID | FiQA |
|---|---|---|
| Keyword | +0.066 (+0.012 to +0.120) | +0.110 (+0.094 to +0.128) |
| Vector, exact | +0.175 (+0.114 to +0.241) | -0.022 (-0.041 to -0.001) |

The range shows where the true difference probably lies, found by redrawing the questions 10,000 times. None of the four ranges includes zero, but two come close to it.

A likely reason: the questions about COVID use exact terms that also appear in the papers, so keywords help. People asking about money use other words than the people answering, so keywords find the wrong things, and rank fusion gives them the same say as the vectors. The lesson is to measure on your own documents before choosing.

**HNSW saves time, and the saving grows.** It was 2 times faster than checking everything with 57,638 documents, and 6 times faster with 171,332. For a small collection the exact search is simpler and good enough.

**`ef` is the trade between speed and misses.** On TREC-COVID:

| HNSW `ef` | Same top 10 as the exact search | p50 |
|---|---|---|
| 10 | 90.6% | 0.2 ms |
| 20 | 95.4% | 0.3 ms |
| 50 | 98.4% | 0.7 ms |
| 100 | 99.0% | 1.1 ms |
| 200 | 99.4% | 2.1 ms |
| 400 | 99.6% | 4.0 ms |

## Building and saving

| | TREC-COVID | FiQA |
|---|---|---|
| Documents | 171,332 | 57,638 |
| Size on disk | 404 MB | 131 MB |
| Load from disk | 0.9 s | 0.2 s |

Building the TREC-COVID index took 327 seconds, about 2 ms for each paper. Loading it again takes under a second. 1,602 of its papers have the same vector as another one.

## Are these numbers right?

- **Vector search:** the [published results](https://github.com/embeddings-benchmark/results) for this model are nDCG@10 of 0.472 on TREC-COVID and 0.369 on FiQA. The exact search here gives the same.
- **Keyword search:** the library `bm25s` was given the same words and settings. Over 648 questions, 99.98% of the top ten documents were the same. The one that differed was a tie. The largest difference in a score was 0.00004%. The library is faster: 0.8 ms against 1.3 ms.

## How far to trust them

- TREC-COVID has only 50 questions, so its ranges are wide.
- Nothing was tuned: not the BM25 settings, not the 60 in the fusion.
- There is no stemming and no list of words to skip. Adding them could make keyword search better, and hybrid with it.
- A document nobody judged counts as wrong, even if it is a good answer.
