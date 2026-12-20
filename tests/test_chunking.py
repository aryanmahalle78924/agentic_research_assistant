from vector_store import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS, chunk_text


def test_short_text_is_one_chunk():
    chunks = chunk_text("hello world", source="a.pdf")
    assert len(chunks) == 1
    assert chunks[0] == {"text": "hello world", "source": "a.pdf", "chunk_index": 0}


def test_chunks_overlap_and_cover_all_words():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_text(" ".join(words), source="doc.pdf")
    first, second = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert len(first) == CHUNK_SIZE_WORDS
    assert first[-CHUNK_OVERLAP_WORDS:] == second[:CHUNK_OVERLAP_WORDS]
    assert chunks[-1]["text"].split()[-1] == "w499"
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_no_redundant_tail_chunk():
    words = " ".join(f"w{i}" for i in range(CHUNK_SIZE_WORDS))
    assert len(chunk_text(words, source="x")) == 1


def test_empty_text():
    assert chunk_text("", source="x") == []


def test_embed_chunks_batches_requests():
    from types import SimpleNamespace

    from vector_store import EMBED_BATCH_SIZE, embed_chunks

    calls = []

    class FakeModels:
        def embed_content(self, model, contents, config):
            calls.append(len(contents))
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0]) for _ in contents])

    import sys
    import types as pytypes

    genai = pytypes.ModuleType("google.genai")
    genai.types = SimpleNamespace(EmbedContentConfig=lambda **kw: kw)
    sys.modules.setdefault("google", pytypes.ModuleType("google"))
    sys.modules["google.genai"] = genai
    sys.modules["google"].genai = genai

    chunks = [{"text": f"c{i}", "source": "x"} for i in range(EMBED_BATCH_SIZE * 2 + 5)]
    embed_chunks(SimpleNamespace(models=FakeModels()), chunks)
    assert calls == [EMBED_BATCH_SIZE, EMBED_BATCH_SIZE, 5]
    assert all("embedding" in c for c in chunks)
