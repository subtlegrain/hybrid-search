# `top.py`

Code: [`src/hybrid_search/top.py`](../src/hybrid_search/top.py). Tests: [`tests/test_bm25.py`](../tests/test_bm25.py).

Both kinds of search end the same way: a long list of scores, of which only the best ten matter.

## Choices worth knowing

- **Do not sort everything.** `partition` finds the k-th best score without putting the rest in order. Only the few documents at or above it are then sorted.
- **Equal scores have a fixed order.** The lower document number wins, so the same search always gives the same answer. The tests use many ties on purpose, and compare with a full sort.

## Check yourself

1. Why does `good` sometimes hold more than k documents?
2. How would you do this if the scores did not fit in memory?
