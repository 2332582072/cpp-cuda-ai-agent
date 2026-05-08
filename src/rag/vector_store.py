"""Vector store abstraction for code chunk indexing and retrieval.

Supports: Chroma (persistent) and InMemory (test/lightweight).
"""

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseVectorStore(ABC):
    """Abstract vector store for code chunks."""

    @abstractmethod
    def add(
        self, chunks: List[Dict], embeddings: List[List[float]]
    ) -> None:
        """Add chunk-embedding pairs to the store.

        Args:
            chunks: List of chunk dicts (from chunker), must include
                    id, content, and metadata fields.
            embeddings: Corresponding embedding vectors.
        """
        ...

    @abstractmethod
    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict] = None,
    ) -> List[Dict]:
        """Retrieve the top-k most similar chunks.

        Args:
            query_embedding: Query vector (must match store dimension).
            top_k: Number of results to return.
            filters: Optional metadata filter (key → value).

        Returns:
            List of dicts, each containing the chunk fields plus a "score" field.
        """
        ...

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored chunks."""
        ...

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored chunks."""
        ...


# ---------------------------------------------------------------------------
# In-Memory vector store (no external dependencies)
# ---------------------------------------------------------------------------

class InMemoryVectorStore(BaseVectorStore):
    """Lightweight in-memory vector store using cosine similarity.

    Stores everything in Python lists — suitable for testing and small datasets.
    """

    def __init__(self):
        self._chunks: List[Dict] = []
        self._embeddings: List[List[float]] = []

    def add(
        self, chunks: List[Dict], embeddings: List[List[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks and embeddings length mismatch: {len(chunks)} vs {len(embeddings)}"
            )
        # Build index lookup for duplicate detection by chunk id
        existing_ids = {c["id"] for c in self._chunks}
        for chunk, emb in zip(chunks, embeddings):
            if chunk["id"] in existing_ids:
                # Overwrite existing
                for i, c in enumerate(self._chunks):
                    if c["id"] == chunk["id"]:
                        self._chunks[i] = chunk
                        self._embeddings[i] = emb
                        break
            else:
                self._chunks.append(chunk)
                self._embeddings.append(emb)
                existing_ids.add(chunk["id"])
        logger.debug(f"Added/updated {len(chunks)} chunks, total: {len(self._chunks)}")

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict] = None,
    ) -> List[Dict]:
        if not self._embeddings:
            return []

        scores = []
        for i, emb in enumerate(self._embeddings):
            # Apply filters — check both top-level and metadata fields
            if filters:
                chunk = self._chunks[i]
                match = True
                for k, v in filters.items():
                    # Top-level field takes priority
                    if k in chunk and chunk[k] == v:
                        continue
                    # Fall back to metadata sub-dict
                    meta = chunk.get("metadata", {})
                    if k in meta and meta[k] == v:
                        continue
                    match = False
                    break
                if not match:
                    continue
            score = _cosine_similarity(query_embedding, emb)
            scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        top = scores[:top_k]

        results = []
        for idx, score in top:
            chunk = dict(self._chunks[idx])
            chunk["score"] = round(score, 4)
            results.append(chunk)
        return results

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()
        self._embeddings.clear()

    def save(self, path: str) -> None:
        """Persist chunks and embeddings to a JSON file."""
        import json

        data = {
            "chunks": self._chunks,
            "embeddings": self._embeddings,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, default=str)
        logger.info(f"Saved {len(self._chunks)} chunks to {path}")

    def load(self, path: str) -> None:
        """Load chunks and embeddings from a JSON file."""
        import json

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._chunks = data["chunks"]
        self._embeddings = data["embeddings"]
        logger.info(f"Loaded {len(self._chunks)} chunks from {path}")


# ---------------------------------------------------------------------------
# Chroma vector store
# ---------------------------------------------------------------------------

_CHROMA_IMPORT_ERROR = None
try:
    import chromadb
except ImportError:
    _CHROMA_IMPORT_ERROR = "chromadb not installed. Run: pip install chromadb"


class ChromaVectorStore(BaseVectorStore):
    """Persistent vector store backed by ChromaDB."""

    def __init__(self, collection_name: str, persist_directory: str):
        if _CHROMA_IMPORT_ERROR:
            raise ImportError(_CHROMA_IMPORT_ERROR)

        self._collection_name = collection_name
        self._persist_dir = persist_directory
        Path(persist_directory).mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"Chroma collection '{collection_name}' ready, "
            f"count={self._collection.count()}"
        )

    def add(
        self, chunks: List[Dict], embeddings: List[List[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")

        ids = []
        documents = []
        metadatas = []
        for chunk in chunks:
            ids.append(chunk["id"])
            documents.append(chunk["content"])
            meta = {
                "file_path": chunk.get("file_path", ""),
                "symbol_name": chunk.get("symbol_name", ""),
                "symbol_type": chunk.get("symbol_type", ""),
                "language": chunk.get("language", ""),
                "start_line": chunk.get("start_line", 0),
                "end_line": chunk.get("end_line", 0),
                "tags": ",".join(chunk.get("metadata", {}).get("tags", [])),
            }
            metadatas.append(meta)

        # Chroma supports upsert natively
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.debug(f"Upserted {len(chunks)} chunks into Chroma")

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict] = None,
    ) -> List[Dict]:
        where_filter = None
        if filters:
            where_filter = {}
            for k, v in filters.items():
                if k in ("start_line", "end_line"):
                    continue  # range filters not supported in simple mode
                where_filter[k] = v

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        if where_filter:
            kwargs["where"] = where_filter

        result = self._collection.query(**kwargs)

        results = []
        if result["ids"] and result["ids"][0]:
            for i, chunk_id in enumerate(result["ids"][0]):
                meta = result["metadatas"][0][i] if result["metadatas"] else {}
                doc = result["documents"][0][i] if result["documents"] else ""
                dist = result["distances"][0][i] if result["distances"] else 0.0
                results.append({
                    "id": chunk_id,
                    "file_path": meta.get("file_path", ""),
                    "symbol_name": meta.get("symbol_name", ""),
                    "symbol_type": meta.get("symbol_type", ""),
                    "language": meta.get("language", ""),
                    "start_line": meta.get("start_line", 0),
                    "end_line": meta.get("end_line", 0),
                    "content": doc,
                    "score": round(1.0 - dist, 4) if dist else 0.0,
                    "metadata": {
                        "tags": (meta.get("tags", "").split(",")
                                 if meta.get("tags") else []),
                    },
                })

        # Apply client-side filters for range fields that Chroma where doesn't support
        if filters:
            results = _apply_client_filters(results, filters)

        return results

    def count(self) -> int:
        return self._collection.count()

    def clear(self) -> None:
        # Delete and recreate the collection
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )


def _apply_client_filters(results: List[Dict], filters: Dict) -> List[Dict]:
    """Post-filter results for fields Chroma where-filter can't handle."""
    filtered = []
    for r in results:
        ok = True
        for k, v in filters.items():
            if k in ("start_line", "end_line"):
                continue  # skip range-intention filters
            if k in r and r[k] != v:
                ok = False
                break
        if ok:
            filtered.append(r)
    return filtered


# ---------------------------------------------------------------------------
# Utility: cosine similarity
# ---------------------------------------------------------------------------

def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_vector_store(config: Dict) -> BaseVectorStore:
    """Create a vector store from configuration.

    Config keys used:
        vector_store.type:                "chroma" | "memory"
        vector_store.collection_name:     Collection name
        vector_store.persist_directory:   Path for Chroma persistence
    """
    vs_cfg = config.get("vector_store", {})
    store_type = vs_cfg.get("type", "memory")
    collection_name = vs_cfg.get("collection_name", "cpp_cuda_code")

    if store_type == "chroma":
        if _CHROMA_IMPORT_ERROR:
            logger.warning(
                f"ChromaDB not available ({_CHROMA_IMPORT_ERROR}) — "
                f"falling back to in-memory store (data will not persist)."
            )
            return InMemoryVectorStore()
        persist_dir = vs_cfg.get("persist_directory", "data/indexes")
        return ChromaVectorStore(
            collection_name=collection_name,
            persist_directory=persist_dir,
        )
    elif store_type in ("memory", "faiss"):
        logger.info(f"Using in-memory vector store (type={store_type})")
        return InMemoryVectorStore()
    else:
        raise ValueError(
            f"Unknown vector store type: {store_type}. "
            f"Valid options: chroma, memory"
        )
