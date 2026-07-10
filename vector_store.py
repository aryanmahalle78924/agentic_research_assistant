"""
Turns uploaded PDFs into searchable chunks. Chunks are embedded with Gemini's
embedding model and kept in memory; search is plain cosine similarity — no
external vector DB needed for a dataset this size.
"""
import io
import numpy as np
import pypdf
from google.genai import types

EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 40


def extract_text(file_bytes: bytes) -> str:
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, source: str) -> list[dict]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + CHUNK_SIZE_WORDS
        chunk_words = words[start:end]
        if chunk_words:
            chunks.append({"text": " ".join(chunk_words), "source": source})
        start = end - CHUNK_OVERLAP_WORDS
    return chunks


def embed_chunks(client, chunks: list[dict]) -> list[dict]:
    """Adds an 'embedding' key to each chunk dict."""
    texts = [c["text"] for c in chunks]
    if not texts:
        return chunks
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    for chunk, emb in zip(chunks, result.embeddings):
        chunk["embedding"] = np.array(emb.values)
    return chunks


def embed_query(client, query: str) -> np.ndarray:
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return np.array(result.embeddings[0].values)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def top_k_chunks(client, query: str, chunks: list[dict], k: int = 4) -> list[dict]:
    if not chunks:
        return []
    query_vec = embed_query(client, query)
    scored = [(cosine_similarity(query_vec, c["embedding"]), c) for c in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:k]]
