# `hnsw.py`

Code: [`src/hybrid_search/hnsw.py`](../src/hybrid_search/hnsw.py). Tests: [`tests/test_vectors.py`](../tests/test_vectors.py).

Finds the closest vectors without looking at most of them. This is what sits behind `.similarity_search()` in many vector databases.

## The idea

Link every document to some of its neighbours. To search, start somewhere and keep stepping to whichever neighbour is closer to the query, until no step helps.

Two things make it work:

- **Layers.** The bottom layer holds every document. Each layer above keeps about 1 in 16 of the one below. A search starts at the top, where few documents mean long steps, and works its way down. It is like using a motorway, then a main road, then a street.
- **A list of candidates.** Following only the best step gets stuck. `ef` is how many good candidates to keep. More of them means a better answer and a slower search.

## Read it in this order

1. `_walk` is the search inside one layer. Everything else uses it.
2. `search` goes down the layers and then walks the bottom one.
3. `add` finds the neighbours of a new document and links both ways.
4. `_choose` decides which neighbours are worth a link.
5. `_link_back` adds the return link, and drops one if there are too many.

## Choices worth knowing

- **Links in different directions.** Linking only to the closest documents would make tight groups with no way out. `_choose` skips a candidate that is easier to reach through a link it already has.
- **Copies stay out of the graph.** The first version failed a test with 300 identical documents. They filled up each other's links, and documents outside the group could not be found. Now copies are kept in a list beside the original. Real collections have copies too: 1,602 of the 171,332 research papers in the benchmark.
- **Marking visits with a number.** Clearing a list of visited documents before every search would take longer than the search. Each search has its own number, so old marks do not count.

## Known limits

- It can miss a close document. The benchmark measures how often.
- Building is slow in Python: about 2 ms for each document.
- Nothing can be deleted.
- One thread. Even two searches at once would mix up each other's marks.

## Check yourself

1. What happens to speed and quality when `ef` goes from 10 to 100?
2. Why link both ways?
3. Why does the bottom layer allow twice as many links?
