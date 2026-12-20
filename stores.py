"""
Where document chunks and their embeddings live.

Two interchangeable backends with the same interface:

- InMemoryStore: plain Python list + numpy cosine similarity. Zero setup,
  data is lost when the Streamlit session ends.
- PgVectorStore: PostgreSQL with the pgvector extension. Chunks persist
  across sessions and restarts, and similarity search runs inside the
  database using an HNSW index on cosine distance.

get_store() picks PgVectorStore when DATABASE_URL is set, otherwise
InMemoryStore, so the app runs with or without Docker.
"""
import os

import numpy as np

from vector_store import EMBEDDING_DIM, cosine_similarity


class InMemoryStore:
    def __init__(self):
        self._chunks: list[dict] = []

    def add(self, chunks: list[dict]) -> int:
        self._chunks.extend(chunks)
        return len(chunks)

    def search(self, query_vec: np.ndarray, k: int = 4) -> list[dict]:
        scored = [(cosine_similarity(query_vec, c["embedding"]), c) for c in self._chunks]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{**c, "score": s} for s, c in scored[:k]]

    def sources(self) -> list[str]:
        return sorted({c["source"] for c in self._chunks})

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks = []


class PgVectorStore:
    """Chunks stored in Postgres. Re-uploading the same file replaces its
    old chunks instead of duplicating them."""

    def __init__(self, dsn: str):
        import psycopg
        from pgvector.psycopg import register_vector

        self._conn = psycopg.connect(dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id          BIGSERIAL PRIMARY KEY,
                source      TEXT NOT NULL,
                chunk_index INT  NOT NULL,
                content     TEXT NOT NULL,
                embedding   vector({EMBEDDING_DIM}) NOT NULL,
                created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (source, chunk_index)
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
            "ON chunks USING hnsw (embedding vector_cosine_ops)"
        )

    def add(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        with self._conn.transaction():
            for source in {c["source"] for c in chunks}:
                self._conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
            with self._conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (source, chunk_index, content, embedding) "
                    "VALUES (%s, %s, %s, %s)",
                    [
                        (c["source"], c.get("chunk_index", i), c["text"], np.asarray(c["embedding"]))
                        for i, c in enumerate(chunks)
                    ],
                )
        return len(chunks)

    def search(self, query_vec: np.ndarray, k: int = 4) -> list[dict]:
        # <=> is pgvector's cosine distance; similarity = 1 - distance
        rows = self._conn.execute(
            "SELECT source, content, 1 - (embedding <=> %s) AS score "
            "FROM chunks ORDER BY embedding <=> %s LIMIT %s",
            (np.asarray(query_vec), np.asarray(query_vec), k),
        ).fetchall()
        return [{"source": r[0], "text": r[1], "score": float(r[2])} for r in rows]

    def sources(self) -> list[str]:
        return [r[0] for r in self._conn.execute("SELECT DISTINCT source FROM chunks ORDER BY source")]

    def count(self) -> int:
        return self._conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def clear(self) -> None:
        self._conn.execute("TRUNCATE chunks")


def get_store():
    dsn = os.environ.get("DATABASE_URL")
    return PgVectorStore(dsn) if dsn else InMemoryStore()
