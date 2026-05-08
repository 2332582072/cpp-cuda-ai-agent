"""Tests for embeddings.py"""

import pytest

from src.rag.embeddings import (
    BaseEmbeddingProvider,
    MockEmbeddingProvider,
    get_embedding_provider,
)


class TestMockEmbeddingProvider:
    def test_returns_correct_number_of_vectors(self):
        provider = MockEmbeddingProvider(dimension=64)
        texts = ["void foo() {}", "int bar() {}", "class Baz {}"]
        vecs = provider.embed_batch(texts)
        assert len(vecs) == 3

    def test_vectors_have_correct_dimension(self):
        for dim in [32, 128, 256]:
            provider = MockEmbeddingProvider(dimension=dim)
            vecs = provider.embed_batch(["hello"])
            assert len(vecs[0]) == dim

    def test_same_text_produces_same_vector(self):
        provider = MockEmbeddingProvider(dimension=64)
        v1 = provider.embed_batch(["hello world"])[0]
        v2 = provider.embed_batch(["hello world"])[0]
        assert v1 == v2

    def test_different_text_produces_different_vector(self):
        provider = MockEmbeddingProvider(dimension=64)
        v1 = provider.embed_batch(["function foo"])[0]
        v2 = provider.embed_batch(["function bar"])[0]
        assert v1 != v2

    def test_vectors_are_normalized(self):
        provider = MockEmbeddingProvider(dimension=64)
        vecs = provider.embed_batch(["test", "hello", "world"])
        for vec in vecs:
            norm = sum(v * v for v in vec) ** 0.5
            assert pytest.approx(norm, 0.001) == 1.0

    def test_different_seeds_produce_different_vectors(self):
        p1 = MockEmbeddingProvider(dimension=64, seed=1)
        p2 = MockEmbeddingProvider(dimension=64, seed=2)
        v1 = p1.embed_batch(["test"])[0]
        v2 = p2.embed_batch(["test"])[0]
        assert v1 != v2

    def test_dimension_property(self):
        provider = MockEmbeddingProvider(dimension=128)
        assert provider.dimension == 128

    def test_empty_list_returns_empty(self):
        provider = MockEmbeddingProvider()
        vecs = provider.embed_batch([])
        assert vecs == []

    def test_batch_processing(self):
        """Batch size should not affect final result count."""
        provider = MockEmbeddingProvider(dimension=32)
        texts = [f"text_{i}" for i in range(10)]
        vecs = provider.embed_batch(texts, batch_size=3)
        assert len(vecs) == 10


class TestGetEmbeddingProvider:
    def test_creates_mock_provider(self):
        config = {"embedding": {"provider": "mock", "dimension": 64}}
        provider = get_embedding_provider(config)
        assert isinstance(provider, MockEmbeddingProvider)
        assert provider.dimension == 64

    def test_mock_default_dimension(self):
        config = {"embedding": {"provider": "mock"}}
        provider = get_embedding_provider(config)
        assert provider.dimension == 256

    def test_unknown_provider_raises(self):
        config = {"embedding": {"provider": "nonexistent"}}
        with pytest.raises(ValueError, match="Unknown embedding provider"):
            get_embedding_provider(config)

    def test_openai_missing_key_falls_back(self):
        config = {"embedding": {"provider": "openai"}, "api_key": {}}
        provider = get_embedding_provider(config)
        # Should fall back to mock instead of raising
        assert isinstance(provider, MockEmbeddingProvider)


class TestBaseEmbeddingProvider:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            BaseEmbeddingProvider()  # type: ignore[abstract]
