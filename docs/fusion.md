# `fusion.py`

Code: [`src/hybrid_search/fusion.py`](../src/hybrid_search/fusion.py). Tests: [`tests/test_index.py`](../tests/test_index.py).

Keyword search and vector search each give a ranking. This turns them into one.

## The idea

Adding the scores does not work: BM25 gives numbers such as 23.7, and a cosine is at most 1. So ignore the scores and use only the places. A document gets `1 / (60 + place)` from each ranking, and the totals decide.

## Choices worth knowing

- **Agreement wins.** A document that is fifth in both rankings beats one that is first in one and missing from the other.
- **The 60 softens the top.** Without it, first place would be worth twice as much as second. With it, the gap is small. The number comes from the paper that introduced the method, and it was not tuned here.
- **Nothing to train.** Weights could do better, but they have to be learned from questions with known answers.

## Known limits

- It cannot tell a clear win from a narrow one, because the scores are gone.
- If one search is much worse than the other, it pulls the result down. [benchmarks.md](benchmarks.md) shows when that happens.

## Check yourself

1. Work out by hand: is third and third better than first and tenth?
2. Why is it a problem to add a BM25 score to a cosine?
