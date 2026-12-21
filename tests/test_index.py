from pathlib import Path

import numpy as np
import pytest

from hybrid_search.fusion import fuse
from hybrid_search.index import HybridIndex
from hybrid_search.metrics import ndcg, recall


def small() -> HybridIndex:
    index = HybridIndex(2)
    index.add("a", "error code E1234 in the printer", [1, 0])
    index.add("b", "the machine will not put ink on paper", [0.9, 0.1])
    index.add("c", "a recipe for soup", [0, 1])
    return index


def test_fusion_by_hand() -> None:
    first, second = [(7, 9.0), (3, 8.0)], [(3, 0.9), (5, 0.8)]
    hits = fuse([first, second])
    assert [n for n, _ in hits] == [3, 7, 5]
    assert [s for _, s in hits] == pytest.approx([1 / 62 + 1 / 61, 1 / 61, 1 / 62])
    assert len(fuse([first, second], k=1)) == 1


def test_each_kind_of_search_covers_for_the_other() -> None:
    index = small()
    # Only the words can find this code: the vector points at the soup.
    assert "a" in [d for d, _ in index.search("E1234", [0, 1], k=2)]
    # Only the vector can find this one: no word matches.
    assert index.search("inkjet broken", [0.9, 0.1])[0][0] == "b"


@pytest.mark.parametrize("vector", [[1, 2, 3], [float("nan"), 0]])
def test_a_bad_document_changes_nothing(vector: list[float]) -> None:
    index = small()
    with pytest.raises(ValueError, match="vector"):
        index.add("d", "text", vector)
    with pytest.raises(ValueError, match="already"):
        index.add("a", "again", [1, 0])
    assert len(index.ids) == len(index.words.lengths) == index.vectors.count == 3


def test_save_and_load(tmp_path: Path) -> None:
    index = small()
    index.save(tmp_path / "saved")
    loaded = HybridIndex.load(tmp_path / "saved")
    assert loaded.search("printer ink", [1, 0]) == index.search("printer ink", [1, 0])
    loaded.add("d", "new", [0.5, 0.5])
    with pytest.raises(ValueError, match="already"):
        loaded.add("a", "again", [1, 0])
    with pytest.raises(FileExistsError):
        index.save(tmp_path / "saved")


def test_a_failed_save_leaves_nothing_under_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = small()

    def full(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as m, pytest.raises(OSError, match="disk full"):
        m.setattr(np, "save", full)
        index.save(tmp_path / "saved")
    assert not (tmp_path / "saved").exists()
    index.save(tmp_path / "saved")


def test_metrics_by_hand() -> None:
    judged = {"a": 2, "b": 1, "c": 0}
    assert recall(["b", "x", "a"], judged, 2) == 0.5
    assert ndcg(["a", "b"], judged, 10) == 1
    # b first: 1/log2(2) + 2/log2(3), against the ideal 2/log2(2) + 1/log2(3)
    assert ndcg(["b", "a"], judged, 10) == pytest.approx((1 + 2 / 1.58496) / (2 + 1 / 1.58496))
    assert recall([], {}, 5) == ndcg(["a"], {"a": 0}, 5) == 0
