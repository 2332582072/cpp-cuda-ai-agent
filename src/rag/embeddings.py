"""Embedding providers for code chunk vectorization.

Supports: OpenAI, sentence-transformers (local), and a mock provider for testing.
"""

import hashlib
import time
import random
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from loguru import logger


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseEmbeddingProvider(ABC):
    """Abstract embedding provider."""

    @abstractmethod
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Embed a list of texts, returning one vector per text.

        Args:
            texts: List of text strings to embed.
            batch_size: Max texts per API call / inference batch.

        Returns:
            List of embedding vectors (each a list of floats), same order as input.
        """
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimension of the embedding vectors produced by this provider."""
        ...


# ---------------------------------------------------------------------------
# OpenAI embedding provider
# ---------------------------------------------------------------------------

_OPENAI_IMPORT_ERROR = None
try:
    from openai import OpenAI
except ImportError:
    _OPENAI_IMPORT_ERROR = "openai package not installed. Run: pip install openai"


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI embedding API provider (text-embedding-3-small, etc.)."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimension: Optional[int] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        if _OPENAI_IMPORT_ERROR:
            raise ImportError(_OPENAI_IMPORT_ERROR)

        self._model = model
        self._dimension = dimension
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._client = OpenAI(api_key=api_key)

    @property
    def dimension(self) -> int:
        if self._dimension:
            return self._dimension
        return 1536  # default for text-embedding-3-small

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        all_vectors: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            vectors = self._embed_with_retry(batch)
            all_vectors.extend(vectors)

        return all_vectors

    def _embed_with_retry(self, texts: List[str]) -> List[List[float]]:
        last_error = None
        for attempt in range(self._max_retries):
            try:
                kwargs = {"model": self._model, "input": texts}
                if self._dimension:
                    kwargs["dimensions"] = self._dimension
                resp = self._client.embeddings.create(**kwargs)
                data = sorted(resp.data, key=lambda d: d.index)
                return [d.embedding for d in data]
            except Exception as e:
                last_error = e
                logger.warning(
                    f"OpenAI embedding attempt {attempt + 1}/{self._max_retries} failed: {e}"
                )
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (attempt + 1))

        raise RuntimeError(
            f"OpenAI embedding failed after {self._max_retries} retries: {last_error}"
        )


# ---------------------------------------------------------------------------
# Sentence-Transformers (local) provider
# ---------------------------------------------------------------------------

_ST_IMPORT_ERROR = None
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    _ST_IMPORT_ERROR = (
        "sentence-transformers not installed. Run: pip install sentence-transformers"
    )


class STEmbeddingProvider(BaseEmbeddingProvider):
    """Local sentence-transformers embedding provider."""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        if _ST_IMPORT_ERROR:
            raise ImportError(_ST_IMPORT_ERROR)

        logger.info(f"Loading sentence-transformers model: {model_name}")
        self._model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._dimension = self._model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded. Dimension: {self._dimension}")

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        try:
            embeddings = self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Sentence-transformers embedding failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Mock embedding provider (for testing)
# ---------------------------------------------------------------------------

class MockEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic mock provider for unit testing — no API calls needed."""

    def __init__(self, dimension: int = 128, seed: int = 42):
        self._dimension = dimension
        self._seed = seed

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        vectors = []
        for text in texts:
            # Deterministic pseudo-random vector from text hash
            h = hashlib.md5(text.encode("utf-8")).digest()
            rng = random.Random(int.from_bytes(h[:8], "big") + self._seed)
            vec = [rng.uniform(-1.0, 1.0) for _ in range(self._dimension)]
            # L2-normalize
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_embedding_provider(config: Dict) -> BaseEmbeddingProvider:
    """Create an embedding provider from configuration.

    Config keys used:
        embedding.provider:  "openai" | "sentence-transformers" | "mock"
        embedding.model:     Model name string
        embedding.batch_size: Batch size (used at call site, not here)
        embedding.dimension:  Optional explicit dimension
        api_key.openai:      OpenAI API key

    Returns:
        A BaseEmbeddingProvider instance.
    """
    emb_cfg = config.get("embedding", {})
    provider_name = emb_cfg.get("provider", "mock")
    model = emb_cfg.get("model", "text-embedding-3-small")
    batch_size = emb_cfg.get("batch_size", 32)
    dimension = emb_cfg.get("dimension")

    if provider_name == "openai":
        openai_key = config.get("api_key", {}).get("openai", "")
        if not openai_key:
            logger.warning(
                "OpenAI API key not configured — falling back to mock provider. "
                "Set OPENAI_API_KEY env var for real embeddings."
            )
            return MockEmbeddingProvider(dimension=dimension or 256)
        return OpenAIEmbeddingProvider(
            api_key=openai_key,
            model=model,
            dimension=dimension,
        )

    elif provider_name == "sentence-transformers":
        return STEmbeddingProvider(model_name=model)

    elif provider_name == "mock":
        dim = dimension or 256
        logger.info(f"Using mock embedding provider (dim={dim})")
        return MockEmbeddingProvider(dimension=dim)

    else:
        raise ValueError(
            f"Unknown embedding provider: {provider_name}. "
            f"Valid options: openai, sentence-transformers, mock"
        )
