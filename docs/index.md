# `index.py`

Code: [`src/hybrid_search/index.py`](../src/hybrid_search/index.py). Tests: [`tests/test_index.py`](../tests/test_index.py).

The search engine as a whole. It keeps the two indexes in step, joins their results and saves them.

## Read it in this order

1. `add` checks a document and then gives it to both indexes.
2. `search` asks both for their best 100 and combines them.
3. `save` and `load` write everything to a folder and read it back.

## Choices worth knowing

- **Check first, change later.** If the vector were refused after the words were stored, the two indexes would count differently from then on, and every later result would point to the wrong document.
- **100 from each, not 10.** A document that is 40th in both rankings can end up in the top ten. With only ten from each it would never be seen.
- **A half-finished save is never found.** The files are written to a folder with another name, which is renamed at the end.
- **The vector comes from outside.** The engine does not care which model made it. It must be the same model for documents and questions.

## Known limits

- Documents cannot be changed or deleted.
- The text itself is not kept, only what is needed to find it.
- `save` does not wait for the disk to confirm, so a power cut right after it could lose the save.

## Check yourself

1. What goes wrong if the question is embedded with another model than the documents?
2. Why does `load` check a version number?
