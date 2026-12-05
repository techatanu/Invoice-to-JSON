"""SQLite review queue for invoices that failed validation."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from invoice2json.rules import Failure

_SCHEMA = """
CREATE TABLE IF NOT EXISTS review (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending',
    extracted   TEXT NOT NULL,
    failures    TEXT NOT NULL,
    corrected   TEXT,
    created_at  TEXT NOT NULL,
    resolved_at TEXT
)
"""


@dataclass
class ReviewItem:
    id: int
    doc_id: str
    status: str
    extracted: dict
    failures: list[dict]
    corrected: dict | None
    created_at: str
    resolved_at: str | None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ReviewQueue:
    def __init__(self, path: str | Path):
        self._path = str(path)
        with self._connect() as db:
            db.execute(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()

    def add(self, doc_id: str, extracted: dict, failures: list[Failure]) -> int:
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO review (doc_id, extracted, failures, created_at) VALUES (?, ?, ?, ?)",
                (doc_id, json.dumps(extracted), json.dumps([asdict(f) for f in failures]), _now()),
            )
            return cur.lastrowid

    def pending(self) -> list[ReviewItem]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM review WHERE status = 'pending' ORDER BY id"
            ).fetchall()
        return [_item(r) for r in rows]

    def get(self, item_id: int) -> ReviewItem | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM review WHERE id = ?", (item_id,)).fetchone()
        return _item(row) if row else None

    def resolve(self, item_id: int, corrected: dict) -> None:
        with self._connect() as db:
            cur = db.execute(
                "UPDATE review SET status = 'resolved', corrected = ?, resolved_at = ? "
                "WHERE id = ? AND status = 'pending'",
                (json.dumps(corrected), _now(), item_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"no pending review item with id {item_id}")


def _item(row: sqlite3.Row) -> ReviewItem:
    return ReviewItem(
        id=row["id"],
        doc_id=row["doc_id"],
        status=row["status"],
        extracted=json.loads(row["extracted"]),
        failures=json.loads(row["failures"]),
        corrected=json.loads(row["corrected"]) if row["corrected"] else None,
        created_at=row["created_at"],
        resolved_at=row["resolved_at"],
    )
