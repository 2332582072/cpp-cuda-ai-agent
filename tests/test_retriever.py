"""Tests for retriever.py"""

import pytest

from src.rag.retriever import Retriever, build_index, get_retriever
from src.rag.embeddings import MockEmbeddingProvider
from src.rag.vector_store import InMemoryVectorStore


def _make_chunk(idx: int, name: str, content: str, language="cuda",
                symbol_type="function", file_path="src/test.cu", tags=None):
    return {
        "id": f"chunk_{idx}",
        "file_path": file_path,
        "symbol_name": name,
        "symbol_type": symbol_type,
        "language": language,
        "start_line": idx * 10 + 1,
        "end_line": idx * 10 + 10,
        "content": content,
        "metadata": {
            "contains_cuda": language == "cuda",
            "contains_socket": "socket" in content.lower(),
            "contains_pthread": False,
            "contains_shared_memory": False,
            "contains_i2c": False,
            "tags": tags or [],
        },
    }


class TestRetriever:
    @pytest.fixture
    def retriever(self):
        provider = MockEmbeddingProvider(dimension=32)
        store = InMemoryVectorStore()
        return Retriever(provider=provider, store=store, default_top_k=5)

    @pytest.fixture
    def populated(self, retriever):
        chunks = [
            _make_chunk(1, "cuda_fft", "CUDA FFT pipeline with cuFFT", tags=["CUDA", "cuFFT"]),
            _make_chunk(2, "udp_loop", "UDP receive loop with socket", language="c++",
                        file_path="src/net.cpp", tags=["Socket", "UDP"]),
            _make_chunk(3, "shm_init", "Shared memory initialization", language="c++",
                        file_path="src/shm.cpp", tags=["shared_memory"]),
            _make_chunk(4, "i2c_read", "I2C sensor data read from device", language="c++",
                        file_path="src/i2c.cpp", tags=["I2C"]),
            _make_chunk(5, "kernel_func", "__global__ void kernel() {}", tags=["CUDA"],
                        symbol_type="kernel"),
        ]
        texts = [c["content"] for c in chunks]
        embeddings = retriever._provider.embed_batch(texts)
        retriever._store.add(chunks, embeddings)
        return retriever

    def test_search_returns_results(self, populated):
        results = populated.search("CUDA FFT")
        assert len(results) >= 1
        assert all("score" in r for r in results)
        assert all("file_path" in r for r in results)
        assert all("content" in r for r in results)

    def test_exact_query_matches_best(self, populated):
        results = populated.search("CUDA FFT pipeline with cuFFT")
        assert results[0]["symbol_name"] == "cuda_fft"
        assert results[0]["score"] > 0.9

    def test_top_k_limits_results(self, populated):
        results = populated.search("code", top_k=2)
        assert len(results) == 2

    def test_language_filter(self, populated):
        results = populated.search("code", language="cuda", top_k=10)
        langs = {r["language"] for r in results}
        assert langs == {"cuda"}

    def test_symbol_type_filter(self, populated):
        results = populated.search("code", symbol_type="kernel", top_k=10)
        types = {r["symbol_type"] for r in results}
        assert types == {"kernel"}

    def test_file_path_filter(self, populated):
        results = populated.search("code", file_path="net", top_k=10)
        paths = {r["file_path"] for r in results}
        assert all("net" in p for p in paths)

    def test_empty_store_returns_empty(self, retriever):
        results = retriever.search("anything")
        assert results == []

    def test_search_formatted(self, populated):
        output = populated.search_formatted("CUDA FFT")
        assert "cuda_fft" in output
        assert "Results:" in output
        assert "score=" in output

    def test_search_formatted_empty(self, retriever):
        output = retriever.search_formatted("test")
        assert "No results found" in output
        assert "index" in output.lower()


class TestBuildIndex:
    def test_build_index_e2e(self, tmp_path):
        """Full pipeline integration test with a real temp project."""
        src_dir = tmp_path / "fake_project"
        src_dir.mkdir()

        (src_dir / "main.cu").write_text(
            "__global__ void myKernel(float* d, int N) {\n"
            "    int i = threadIdx.x;\n"
            "    d[i] *= 2.0f;\n"
            "}\n"
            "\n"
            "void host_func() {\n"
            "    myKernel<<<1,256>>>(nullptr, 0);\n"
            "}\n",
            encoding="utf-8",
        )
        (src_dir / "utils.cpp").write_text(
            "int add(int a, int b) {\n    return a + b;\n}\n",
            encoding="utf-8",
        )

        config = {
            "embedding": {"provider": "mock", "dimension": 64, "batch_size": 32},
            "vector_store": {"type": "memory"},
            "retriever": {"top_k": 5},
        }

        n = build_index(str(src_dir), config)
        assert n >= 2  # at least 2 chunks from 2 files

    def test_build_index_empty_dir(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        config = {
            "embedding": {"provider": "mock"},
            "vector_store": {"type": "memory"},
        }
        n = build_index(str(empty), config)
        assert n == 0


class TestGetRetriever:
    def test_returns_retriever_with_defaults(self):
        config = {
            "embedding": {"provider": "mock", "dimension": 64},
            "vector_store": {"type": "memory"},
            "retriever": {"top_k": 10},
        }
        r = get_retriever(config)
        assert isinstance(r, Retriever)
        assert r._default_top_k == 10


class TestSampleProjectRetrieval:
    """Integration test with the real sample C++/CUDA project."""

    @pytest.fixture(scope="class")
    def sample_retriever(self):
        from pathlib import Path
        sample = Path(__file__).parent.parent / "examples" / "sample_cuda_project"
        if not sample.is_dir():
            pytest.skip("sample project not found")

        config = {
            "embedding": {"provider": "mock", "dimension": 64, "batch_size": 32},
            "vector_store": {"type": "memory"},
            "retriever": {"top_k": 5},
        }

        provider = MockEmbeddingProvider(dimension=64)
        store = InMemoryVectorStore()
        n = build_index(str(sample), config, provider=provider, store=store)
        assert n >= 8

        return Retriever(provider=provider, store=store, default_top_k=5)

    def test_search_structure(self, sample_retriever):
        """Results must have proper metadata regardless of mock embedding order."""
        results = sample_retriever.search("CUDA FFT pipeline")
        assert len(results) >= 1
        for r in results:
            assert "id" in r
            assert "file_path" in r
            assert "symbol_name" in r
            assert "symbol_type" in r
            assert "start_line" in r
            assert "end_line" in r
            assert "content" in r
            assert "score" in r

    def test_search_language_filter(self, sample_retriever):
        """Language filter should only return matching languages."""
        results = sample_retriever.search("code", language="cuda", top_k=10)
        for r in results:
            assert r["language"] == "cuda"

    def test_search_symbol_type_filter(self, sample_retriever):
        """Symbol type filter should only return matching types."""
        results = sample_retriever.search("code", symbol_type="class", top_k=10)
        for r in results:
            assert r["symbol_type"] == "class"

    def test_search_i2c(self, sample_retriever):
        results = sample_retriever.search("I2C device sensor")
        assert len(results) >= 1
        names = [r["symbol_name"] for r in results]
        assert "I2CController" in names or any("i2c" in n.lower() for n in names)

    def test_search_returns_file_path_and_line(self, sample_retriever):
        results = sample_retriever.search("function main")
        assert len(results) >= 1
        for r in results:
            assert "file_path" in r
            assert r["start_line"] > 0
            assert r["end_line"] > 0

    def test_search_formatted_includes_all_sections(self, sample_retriever):
        output = sample_retriever.search_formatted("CUDA FFT pipeline")
        assert "Query:" in output
        assert "Results:" in output
        assert "score=" in output
