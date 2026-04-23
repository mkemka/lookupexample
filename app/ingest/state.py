"""SQLite-backed state for incremental reindexing.

Schema: `files(path PK, checksum, size, mtime, document_id, last_indexed_ts, chunk_count)`.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    checksum TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    document_id TEXT NOT NULL,
    last_indexed_ts REAL NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS files_checksum_idx ON files(checksum);
CREATE INDEX IF NOT EXISTS files_document_id_idx ON files(document_id);
"""


class IngestState:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def get(self, path: str) -> dict | None:
        with self._conn() as c:
            r = c.execute(
                "SELECT path, checksum, size, mtime, document_id, last_indexed_ts, chunk_count "
                "FROM files WHERE path = ?",
                (path,),
            ).fetchone()
        if not r:
            return None
        keys = ["path", "checksum", "size", "mtime", "document_id", "last_indexed_ts", "chunk_count"]
        return dict(zip(keys, r, strict=True))

    def upsert(
        self,
        *,
        path: str,
        checksum: str,
        size: int,
        mtime: float,
        document_id: str,
        chunk_count: int,
    ) -> None:
        with self._conn() as c:
            c.execute(
                """
                INSERT INTO files(path,checksum,size,mtime,document_id,last_indexed_ts,chunk_count)
                VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(path) DO UPDATE SET
                  checksum=excluded.checksum,
                  size=excluded.size,
                  mtime=excluded.mtime,
                  document_id=excluded.document_id,
                  last_indexed_ts=excluded.last_indexed_ts,
                  chunk_count=excluded.chunk_count
                """,
                (path, checksum, size, mtime, document_id, time.time(), chunk_count),
            )

    def delete(self, path: str) -> str | None:
        """Remove a file row. Returns the document_id if it existed."""
        with self._conn() as c:
            r = c.execute("SELECT document_id FROM files WHERE path = ?", (path,)).fetchone()
            if not r:
                return None
            c.execute("DELETE FROM files WHERE path = ?", (path,))
            return r[0]

    def all_paths(self) -> list[str]:
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT path FROM files").fetchall()]

    def all_document_ids(self) -> list[str]:
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT document_id FROM files").fetchall()]
