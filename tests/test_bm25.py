import math
from pathlib import Path

import numpy as np
import pytest

from hybrid_search.bm25 import BM25Index, tokenize
from hybrid_search.top import top


def build(*texts: str) -> BM25Index:
    index = BM25Index()
    for text in texts:
        index.add(text)
    return index


def test_score_matches_the_formula_worked_out_by_hand() -> None:
    index = build("cat cat dog", "dog")
    # N=2, "cat" is in 1 document, twice, in a document of 3 words where the average is 2.
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2))
    [(doc, score)] = index.search("cat")
    assert doc == 0 and score == pytest.approx(expected)


def test_rare_words_beat_common_ones() -> None:
    assert build("the the the", "the otter", "the a").search("the otter")[0][0] == 1


def test_shorter_document_wins_when_counts_match() -> None:
    assert [d for d, _ in build("cat " + "x " * 50, "cat x").search("cat")] == [1, 0]


def test_adding_after_a_search_updates_the_scores() -> None:
    index = build("cat", "dog")
    index.search("cat")
    index.add("cat and many more words")
    assert index.search("cat") == build("cat", "dog", "cat and many more words").search("cat")


def test_nepali_words_stay_whole() -> None:
    assert tokenize("नेपाल राम्रो छ।") == ["नेपाल", "राम्रो", "छ"]
    assert build("नेपाल राष्ट्र बैंक", "काठमाडौं").search("बैंक")[0][0] == 0


@pytest.mark.parametrize("query", ["", "missing", "!!"])
def test_no_match_is_an_empty_list(query: str) -> None:
    assert build("cat").search(query) == [] and BM25Index().search(query) == []


def test_empty_documents_do_not_divide_by_zero() -> None:
    assert build("", "").search("cat") == [] and build("", "cat").search("cat")[0][0] == 1


def test_save_and_load(tmp_path: Path) -> None:
    index = build("नेपाल cat cat", "", "dog cat")
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path)
    assert loaded.search("cat नेपाल") == index.search("cat नेपाल")
    loaded.add("cat dog")
    index.add("cat dog")
    assert loaded.search("cat dog") == index.search("cat dog")


def test_top_agrees_with_sorting_everything() -> None:
    rng = np.random.default_rng(0)
    for size in (0, 1, 5, 200):
        scores = rng.integers(0, 20, size).astype(np.float32)  # few values, so many ties
        everything = sorted(enumerate(scores.tolist()), key=lambda hit: (-hit[1], hit[0]))
        for k in (0, 1, 10, 500):
            assert top(scores, k) == everything[:k]
