import math

import pytest

from hybrid_search.bm25 import BM25Index, tokenize


def build(*texts: str) -> BM25Index:
    index = BM25Index()
    for i, text in enumerate(texts):
        index.add(str(i), text)
    return index


def test_score_matches_the_formula_worked_out_by_hand() -> None:
    index = build("cat cat dog", "dog")
    # N=2, "cat" is in 1 document, twice, in a document of 3 words where the average is 2.
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2))
    [(doc, score)] = index.search("cat")
    assert doc == "0" and score == pytest.approx(expected)


def test_rare_words_beat_common_ones() -> None:
    assert build("the the the", "the otter", "the a").search("the otter")[0][0] == "1"


def test_shorter_document_wins_when_counts_match() -> None:
    assert [d for d, _ in build("cat " + "x " * 50, "cat x").search("cat")] == ["1", "0"]


def test_nepali_words_stay_whole() -> None:
    assert tokenize("नेपाल राम्रो छ।") == ["नेपाल", "राम्रो", "छ"]
    assert build("नेपाल राष्ट्र बैंक", "काठमाडौं").search("बैंक")[0][0] == "0"


def test_ties_keep_the_order_documents_were_added() -> None:
    assert [d for d, _ in build("cat", "cat", "cat").search("cat", k=2)] == ["0", "1"]


@pytest.mark.parametrize("query", ["", "missing", "!!"])
def test_no_match_is_an_empty_list(query: str) -> None:
    assert build("cat").search(query) == []
    assert BM25Index().search(query) == []


def test_empty_documents_do_not_divide_by_zero() -> None:
    assert build("", "").search("cat") == []


def test_the_same_id_twice_is_refused() -> None:
    index = build("cat")
    with pytest.raises(ValueError, match="already"):
        index.add("0", "dog")
