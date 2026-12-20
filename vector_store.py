"""
Turns uploaded PDFs into searchable chunks and embeds them with Gemini's
embedding model. Storage and search live in stores.py (in-memory or pgvector).
"""
import io

import numpy as np
import pypdf

EMBEDDING_MODEL = "gemini-embedding-001"
# 768 dims keeps vectors small and fits pgvector's HNSW index (max 2000 dims).
EMBEDDING_DIM = 768
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 40
# The Gemini embedding API accepts at most 100 texts per request.
EMBED_BATCH_SIZE = 100


def extract_text(file_bytes: bytes) -> str:
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    if reader.is_encrypted:
        reader.decrypt("")  # many "protected" PDFs only restrict printing/copying
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    # Some PDFs contain NUL bytes, which PostgreSQL text columns reject.
    return text.replace("\x00", "")


def chunk_text(text: str, source: str) -> list[dict]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + CHUNK_SIZE_WORDS
        chunk_words = words[start:end]
        if chunk_words:
            chunks.append({"text": " ".join(chunk_words), "source": source, "chunk_index": len(chunks)})
        if end >= len(words):
            break
        start = end - CHUNK_OVERLAP_WORDS
    return chunks


def embed_chunks(client, chunks: list[dict]) -> list[dict]:
    """Adds an 'embedding' key to each chunk dict."""
    from google.genai import types

    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=[c["text"] for c in batch],
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=EMBEDDING_DIM),
        )
        for chunk, emb in zip(batch, result.embeddings):
            chunk["embedding"] = np.array(emb.values)
    return chunks


def embed_query(client, query: str) -> np.ndarray:
    from google.genai import types

    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=EMBEDDING_DIM),
    )
    return np.array(result.embeddings[0].values)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0
