"""Tests for vector_store.py"""

import pytest

from src.rag.vector_store import (
    InMemoryVectorStore,
    get_vector_store,
    _cosine_similarity,
)


# Sample chunks matching the chunker output format
def _make_chunk(idx: int, name: str, content: str, tags=None) -> dict:
    return {
        "id": f"chunk_{idx}",
        "file_path": f"src/{name}.cu",
        "symbol_name": name,
        "symbol_type": "function",
        "language": "cuda",
        "start_line": idx * 10 + 1,
        "end_line": idx * 10 + 10,
        "content": content,
        "metadata": {
            "contains_cuda": True,
            "contains_socket": False,
            "contains_pthread": False,
            "contains_shared_memory": False,
            "contains_i2c": False,
            "tags": tags or [],
        },
    }


class TestCosineSimilarity:
    def test_identical_vectors(self):
        vec = [1.0, 2.0, 3.0]
        assert _cosine_similarity(vec, vec) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        assert _cosine_similarity(a, b) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert _cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_zero_vector(self):
        assert _cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


class TestInMemoryVectorStore:
    def test_add_and_count(self):
        store = InMemoryVectorStore()
        chunks = [
            _make_chunk(1, "foo", "void foo() {}"),
            _make_chunk(2, "bar", "int bar() { return 1; }"),
        ]
        embeddings = [[0.1] * 16, [0.2] * 16]
        store.add(chunks, embeddings)
        assert store.count() == 2

    def test_query_returns_top_k(self):
        store = InMemoryVectorStore()
        chunks = [
            _make_chunk(1, "foo", "aaaa"),
            _make_chunk(2, "bar", "bbbb"),
            _make_chunk(3, "baz", "aabb"),
        ]
        embeddings = [
            [1.0, 0.0],  # "aaaa" — close to query
            [0.0, 1.0],  # "bbbb" — far from query
            [0.7, 0.3],  # "aabb" — somewhat close
        ]
        store.add(chunks, embeddings)

        query_vec = [1.0, 0.0]
        results = store.query(query_vec, top_k=2)
        assert len(results) == 2
        assert results[0]["id"] == "chunk_1"  # foo is closest
        assert "score" in results[0]
        assert results[0]["score"] >= results[1]["score"]

    def test_query_returns_content(self):
        store = InMemoryVectorStore()
        store.add(
            [_make_chunk(1, "main", "int main() { return 0; }")],
            [[0.5] * 16],
        )
        results = store.query([0.5] * 16, top_k=1)
        assert results[0]["content"] == "int main() { return 0; }"

    def test_query_returns_metadata(self):
        store = InMemoryVectorStore()
        store.add(
            [_make_chunk(1, "kernel", "__global__ void kernel() {}", tags=["CUDA"])],
            [[0.5] * 16],
        )
        results = store.query([0.5] * 16, top_k=1)
        assert results[0]["symbol_name"] == "kernel"
        assert results[0]["symbol_type"] == "function"
        assert results[0]["language"] == "cuda"

    def test_empty_store_returns_empty(self):
        store = InMemoryVectorStore()
        results = store.query([1.0, 0.0])
        assert results == []

    def test_upsert_overwrites_duplicate_ids(self):
        store = InMemoryVectorStore()
        c1 = _make_chunk(1, "foo", "original")
        store.add([c1], [[0.1] * 16])

        c2 = _make_chunk(1, "foo", "updated")
        store.add([c2], [[0.9] * 16])

        assert store.count() == 1
        results = store.query([0.9] * 16, top_k=1)
        assert results[0]["content"] == "updated"

    def test_clear_removes_all(self):
        store = InMemoryVectorStore()
        store.add(
            [_make_chunk(1, "foo", "data")],
            [[0.5] * 16],
        )
        assert store.count() == 1
        store.clear()
        assert store.count() == 0

    def test_mismatched_lengths_raises(self):
        store = InMemoryVectorStore()
        with pytest.raises(ValueError, match="length mismatch"):
            store.add(
                [_make_chunk(1, "f", "x"), _make_chunk(2, "g", "y")],
                [[0.5] * 16],
            )

    def test_metadata_filter(self):
        store = InMemoryVectorStore()
        c1 = _make_chunk(1, "cuda_func", "cuda code", tags=["CUDA"])
        c2 = _make_chunk(2, "socket_func", "socket code", tags=["Socket"])
        store.add(
            [c1, c2],
            [[1.0, 0.0], [0.0, 1.0]],
        )
        # Filter to only Socket-tagged chunks; query near c2
        results = store.query([0.0, 1.0], top_k=5, filters={"tags": ["Socket"]})
        assert len(results) == 1
        assert results[0]["id"] == "chunk_2"

    def test_batch_add(self):
        store = InMemoryVectorStore()
        chunks = [_make_chunk(i, f"func_{i}", f"content_{i}") for i in range(50)]
        embeddings = [[float(i) / 50] * 32 for i in range(50)]
        store.add(chunks, embeddings)
        assert store.count() == 50


class TestGetVectorStore:
    def test_creates_memory_store(self):
        config = {"vector_store": {"type": "memory"}}
        store = get_vector_store(config)
        assert isinstance(store, InMemoryVectorStore)

    def test_memory_is_default(self):
        store = get_vector_store({})
        assert isinstance(store, InMemoryVectorStore)

    def test_faiss_alias_uses_memory(self):
        config = {"vector_store": {"type": "faiss"}}
        store = get_vector_store(config)
        assert isinstance(store, InMemoryVectorStore)

    def test_unknown_type_raises(self):
        config = {"vector_store": {"type": "pinecone"}}
        with pytest.raises(ValueError, match="Unknown vector store type"):
            get_vector_store(config)


class TestIntegrationWithEmbeddings:
    """End-to-end: embed chunks → store → query."""

    def test_full_flow(self):
        from src.rag.embeddings import MockEmbeddingProvider

        store = InMemoryVectorStore()
        provider = MockEmbeddingProvider(dimension=32)

        chunks = [
            _make_chunk(1, "fft_pipeline", "CUDA FFT pipeline with cuFFT",
                        tags=["CUDA", "cuFFT"]),
            _make_chunk(2, "udp_recv", "UDP receive loop with socket",
                        tags=["Socket", "UDP"]),
            _make_chunk(3, "shm_init", "Shared memory initialization",
                        tags=["shared_memory"]),
            _make_chunk(4, "i2c_read", "I2C sensor data read",
                        tags=["I2C"]),
        ]

        texts = [c["content"] for c in chunks]
        embeddings = provider.embed_batch(texts)
        store.add(chunks, embeddings)

        # Query: same text should match itself (mock is deterministic)
        query_vec = provider.embed_batch(["CUDA FFT pipeline with cuFFT"])[0]
        results = store.query(query_vec, top_k=2)

        assert len(results) == 2
        assert results[0]["symbol_name"] == "fft_pipeline"
        assert results[0]["score"] > 0.9  # near-identical
        assert results[0]["file_path"] == "src/fft_pipeline.cu"
        assert results[0]["start_line"] == 11
        assert results[0]["end_line"] == 20

        # Verify all results have required fields
        for r in results:
            assert "id" in r
            assert "file_path" in r
            assert "symbol_name" in r
            assert "score" in r
            assert "content" in r
