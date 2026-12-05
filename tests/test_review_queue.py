import pytest

from invoice2json.review_queue import ReviewQueue
from invoice2json.rules import Failure

FAILURES = [Failure(rule="total", field="total", message="total 1500 != computed 1475")]
EXTRACTED = {"invoice_number": "MH/0042", "total": 1500}


def test_added_item_is_pending_with_its_failures(tmp_path):
    q = ReviewQueue(tmp_path / "q.db")
    item_id = q.add("doc-1", EXTRACTED, FAILURES)

    [item] = q.pending()
    assert item.id == item_id
    assert item.doc_id == "doc-1"
    assert item.status == "pending"
    assert item.extracted == EXTRACTED
    assert item.failures == [{"rule": "total", "field": "total",
                              "message": "total 1500 != computed 1475"}]


def test_resolving_stores_correction_and_leaves_pending(tmp_path):
    q = ReviewQueue(tmp_path / "q.db")
    item_id = q.add("doc-1", EXTRACTED, FAILURES)

    q.resolve(item_id, {"invoice_number": "MH/0042", "total": 1475})

    assert q.pending() == []
    item = q.get(item_id)
    assert item.status == "resolved"
    assert item.corrected == {"invoice_number": "MH/0042", "total": 1475}
    assert item.resolved_at is not None


def test_queue_persists_across_instances(tmp_path):
    path = tmp_path / "q.db"
    ReviewQueue(path).add("doc-1", EXTRACTED, FAILURES)
    assert [i.doc_id for i in ReviewQueue(path).pending()] == ["doc-1"]


def test_pending_lists_oldest_first(tmp_path):
    q = ReviewQueue(tmp_path / "q.db")
    q.add("a", EXTRACTED, FAILURES)
    q.add("b", EXTRACTED, FAILURES)
    assert [i.doc_id for i in q.pending()] == ["a", "b"]


def test_resolving_unknown_id_raises(tmp_path):
    with pytest.raises(KeyError):
        ReviewQueue(tmp_path / "q.db").resolve(999, {})


def test_resolving_twice_raises(tmp_path):
    q = ReviewQueue(tmp_path / "q.db")
    item_id = q.add("doc-1", EXTRACTED, FAILURES)
    q.resolve(item_id, {})
    with pytest.raises(KeyError):
        q.resolve(item_id, {})


def test_get_unknown_id_returns_none(tmp_path):
    assert ReviewQueue(tmp_path / "q.db").get(1) is None
