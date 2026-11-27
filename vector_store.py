import json
import math
import sqlite3
import threading
from datetime import datetime, timezone


class VectorStore:
    def __init__(self, database_path):
        self.connection = sqlite3.connect(database_path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    embedding_space TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self.connection.commit()

    def count(self, embedding_space=None):
        with self.lock:
            if embedding_space:
                row = self.connection.execute(
                    "SELECT COUNT(*) AS count FROM documents WHERE embedding_space = ?",
                    (embedding_space,),
                ).fetchone()
            else:
                row = self.connection.execute(
                    "SELECT COUNT(*) AS count FROM documents"
                ).fetchone()
            return row["count"]

    def list_documents(self):
        with self.lock:
            rows = self.connection.execute(
                """
                SELECT id, title, content, embedding_space, created_at
                FROM documents ORDER BY created_at DESC, title COLLATE NOCASE
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def add(self, document_id, title, content, embedding, embedding_space):
        with self.lock:
            self.connection.execute(
                """
                INSERT INTO documents
                    (id, title, content, embedding, dimensions, embedding_space, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    title,
                    content,
                    json.dumps(embedding, separators=(",", ":")),
                    len(embedding),
                    embedding_space,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            self.connection.commit()

    def search(self, query_embedding, embedding_space, limit):
        with self.lock:
            rows = self.connection.execute(
                """
                SELECT id, title, content, embedding, dimensions, embedding_space, created_at
                FROM documents WHERE embedding_space = ?
                """,
                (embedding_space,),
            ).fetchall()

        results = []
        query_norm = math.sqrt(sum(value * value for value in query_embedding))
        if not query_norm:
            return []

        for row in rows:
            vector = json.loads(row["embedding"])
            if row["dimensions"] != len(query_embedding) or len(vector) != len(query_embedding):
                continue
            vector_norm = math.sqrt(sum(value * value for value in vector))
            if not vector_norm:
                continue
            score = sum(a * b for a, b in zip(query_embedding, vector))
            score /= query_norm * vector_norm
            result = dict(row)
            result.pop("embedding")
            result.pop("embedding_space")
            result["score"] = max(-1.0, min(1.0, score))
            results.append(result)

        results.sort(key=lambda result: (-result["score"], result["title"].casefold()))
        return results[:limit]

    def delete(self, document_id):
        with self.lock:
            cursor = self.connection.execute(
                "DELETE FROM documents WHERE id = ?", (document_id,)
            )
            self.connection.commit()
            return cursor.rowcount > 0

    def close(self):
        with self.lock:
            self.connection.close()
