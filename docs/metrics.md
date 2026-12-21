# `metrics.py`

Code: [`src/hybrid_search/metrics.py`](../src/hybrid_search/metrics.py). Tests: [`tests/test_index.py`](../tests/test_index.py).

Says how good a ranking is, using questions whose right answers people have already marked.

- **Recall@10:** of all the relevant documents, how many are in the first ten?
- **nDCG@10:** the same idea, but a very relevant document counts more than a slightly relevant one, and first place counts more than tenth. A perfect ranking gets 1.

## Choices worth knowing

- **Two measures, because each hides something.** If a question has 300 relevant documents, recall@10 can never be above 0.03, however good the search. nDCG@10 can still reach 1.
- **A document nobody judged counts as wrong.** That is the usual rule, and it is unfair to a search that finds good documents the judges never saw.

## Check yourself

1. Two searches both find the right document, one in first place and one in tenth. Which measure tells them apart?
2. Why does nDCG divide by the best possible score?
