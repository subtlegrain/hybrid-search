# `exact.py`

Code: [`src/hybrid_search/exact.py`](../src/hybrid_search/exact.py). Tests: [`tests/test_vectors.py`](../tests/test_vectors.py).

Compares the query with every document. It is never wrong, so it is the answer key for the faster search in [hnsw.md](hnsw.md).

## The idea

A model turns a text into a list of numbers, a vector. Texts that mean similar things get vectors that point in similar directions. The **cosine** measures that: 1 is the same direction, 0 is unrelated.

## Choices worth knowing

- **Every vector is scaled to length 1 first.** Then the cosine is a plain dot product, and all documents can be compared with one matrix multiplication.
- **An all-zero vector stays zero.** It has no direction, and dividing by its length would give errors that spread through the results.

## Should you use this one?

Often, yes. For some tens of thousands of documents it takes a few milliseconds, needs no building and never misses. See [benchmarks.md](benchmarks.md) for where the fast index starts to pay off.

## Check yourself

1. How does the time grow when the number of documents doubles?
2. Why does scaling the vectors not change which document is closest by cosine?
