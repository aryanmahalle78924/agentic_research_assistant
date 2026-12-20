import os

import numpy as np
import pytest

from stores import InMemoryStore
from vector_store import EMBEDDING_DIM


def _vec(*hot):
    v = np.zeros(EMBEDDING_DIM)
    for i in hot:
        v[i] = 1.0
    return v


def _chunks():
    return [
        {"source": "license.pdf", "chunk_index": 0, "text": "annual fee", "embedding": _vec(0)},
        {"source": "license.pdf", "chunk_index": 1, "text": "termination", "embedding": _vec(1)},
        {"source": "api.pdf", "chunk_index": 0, "text": "rate limit", "embedding": _vec(2)},
    ]


def _check_store(store):
    store.clear()
    store.add(_chunks())
    assert store.count() == 3
    assert store.sources() == ["api.pdf", "license.pdf"]
    top = store.search(_vec(2), k=1)[0]
    assert top["text"] == "rate limit"
    assert top["score"] == pytest.approx(1.0)
    store.clear()
    assert store.count() == 0


def test_in_memory_store():
    _check_store(InMemoryStore())


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs Postgres with pgvector")
def test_pgvector_store():
    from stores import PgVectorStore

    store = PgVectorStore(os.environ["DATABASE_URL"])
    _check_store(store)
    # re-uploading a file replaces its chunks instead of duplicating them
    store.add(_chunks())
    store.add(_chunks()[:2])
    assert store.count() == 3
    store.clear()
