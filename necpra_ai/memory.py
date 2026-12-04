"""Explicitly user-controlled local memory for non-sensitive preferences and notes."""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path


class LocalMemoryStore:
    """SQLite store; production app integration must place it in encrypted app storage."""

    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def add(self, content: str, category: str = "preference", *, user_confirmed: bool = False) -> str:
        if not user_confirmed:
            raise PermissionError("memory may only be added after explicit user confirmation")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("memory content must be non-empty")
        if not isinstance(category, str) or not category.strip():
            raise ValueError("memory category must be non-empty")
        memory_id = str(uuid.uuid4())
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO memories (id, category, content) VALUES (?, ?, ?)",
                (memory_id, category.strip(), content.strip()),
            )
        return memory_id

    def list(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, category, content, created_at, updated_at FROM memories ORDER BY created_at, id"
            ).fetchall()
        return [dict(row) for row in rows]

    def update(self, memory_id: str, content: str, *, user_confirmed: bool = False) -> None:
        if not user_confirmed:
            raise PermissionError("memory may only be changed after explicit user confirmation")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("memory content must be non-empty")
        with self._connect() as connection:
            result = connection.execute(
                "UPDATE memories SET content = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (content.strip(), memory_id),
            )
            if result.rowcount == 0:
                raise KeyError(memory_id)

    def delete(self, memory_id: str, *, user_confirmed: bool = False) -> None:
        if not user_confirmed:
            raise PermissionError("memory may only be deleted after explicit user confirmation")
        with self._connect() as connection:
            result = connection.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            if result.rowcount == 0:
                raise KeyError(memory_id)
