"""RAG retrieval pipeline: embed query → search vector store → return results.

Also provides the `build_index` function that orchestrates the full pipeline:
scan → chunk → embed → store.
"""

from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

from src.rag.embeddings import BaseEmbeddingProvider, get_embedding_provider
from src.rag.vector_store import BaseVectorStore, get_vector_store
from src.parser.file_scanner import scan_directory
from src.parser.chunker import chunk_files


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def build_index(
    project_dir: str,
    config: Dict,
    *,
    store: Optional[BaseVectorStore] = None,
    provider: Optional[BaseEmbeddingProvider] = None,
) -> int:
    """Build a full code index for a C++/CUDA project.

    Pipeline: scan → chunk → embed → store

    Args:
        project_dir: Path to the project root.
        config: Full configuration dict.
        store: Optional pre-built vector store.
        provider: Optional pre-built embedding provider.

    Returns:
        Number of chunks indexed.
    """
    root = Path(project_dir).resolve()
    logger.info(f"Building index for: {root}")

    # 1. Scan
    max_size = config.get("scanner", {}).get("max_file_size", 5 * 1024 * 1024)
    scanned = scan_directory(str(root), max_file_size=max_size)
    if not scanned:
        logger.warning(f"No source files found in {root}")
        return 0
    logger.info(f"Step 1/4: Scanned {len(scanned)} files")

    # 2. Chunk
    chunks = chunk_files(scanned)
    logger.info(f"Step 2/4: Created {len(chunks)} chunks")

    # 3. Embed
    if provider is None:
        provider = get_embedding_provider(config)
    texts = [c["content"] for c in chunks]
    batch_size = config.get("embedding", {}).get("batch_size", 32)
    embeddings = provider.embed_batch(texts, batch_size=batch_size)
    logger.info(f"Step 3/4: Generated {len(embeddings)} embeddings (dim={provider.dimension})")

    # 4. Store
    if store is None:
        store = get_vector_store(config)
    store.add(chunks, embeddings)
    logger.info(f"Step 4/4: Stored {store.count()} chunks in vector store")

    return len(chunks)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

class Retriever:
    """Natural-language code retriever using embedding + vector search."""

    def __init__(
        self,
        provider: BaseEmbeddingProvider,
        store: BaseVectorStore,
        default_top_k: int = 5,
    ):
        self._provider = provider
        self._store = store
        self._default_top_k = default_top_k

    @property
    def store(self) -> BaseVectorStore:
        return self._store

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        language: Optional[str] = None,
        file_path: Optional[str] = None,
        symbol_type: Optional[str] = None,
    ) -> List[Dict]:
        """Search code chunks by natural language query.

        Args:
            query: Natural language query (Chinese or English).
            top_k: Number of results (defaults to retriever's default).
            language: Optional language filter (e.g., 'cuda', 'c++').
            file_path: Optional file path substring filter.
            symbol_type: Optional symbol type filter (e.g., 'function', 'kernel').

        Returns:
            List of result dicts with: id, file_path, symbol_name, symbol_type,
            language, start_line, end_line, content, score, metadata.
        """
        if top_k is None:
            top_k = self._default_top_k

        # Build metadata filters
        filters: Dict = {}
        if language:
            filters["language"] = language
        if symbol_type:
            filters["symbol_type"] = symbol_type

        # Embed query
        query_embedding = self._provider.embed_batch([query])[0]

        # Search
        results = self._store.query(query_embedding, top_k=top_k, filters=filters)

        # Client-side file path filter (substring match)
        if file_path:
            results = [
                r for r in results
                if file_path.lower() in r.get("file_path", "").lower()
            ]

        # Trim to top_k after filtering
        results = results[:top_k]

        logger.info(
            f"Search '{query[:60]}' → {len(results)} results "
            f"(top_k={top_k}, filters={filters})"
        )
        return results

    def search_formatted(self, query: str, top_k: int = 5) -> str:
        """Search and return a human-readable formatted string."""
        results = self.search(query, top_k=top_k)

        if not results:
            return f"No results found for: {query}\n\nTry indexing a project first:\n  python src/main.py index <project_dir>"

        lines = [f"Query: {query}", f"Results: {len(results)}", "=" * 60]
        for i, r in enumerate(results, 1):
            lines.append(
                f"\n[{i}] {r['file_path']}:{r['start_line']}-{r['end_line']}"
                f"  {r['symbol_name']}  ({r.get('symbol_type', '?')})"
                f"  score={r.get('score', 0):.3f}"
            )
            tags = r.get("metadata", {}).get("tags", [])
            if tags:
                lines.append(f"    tags: [{', '.join(tags)}]")
            # Show first 3 lines of code
            code_preview = "\n".join(
                r.get("content", "").split("\n")[:3]
            )
            lines.append(f"    code: {code_preview[:200]}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_retriever(config: Dict) -> Retriever:
    """Create a Retriever from configuration.

    Uses the default vector store and embedding provider from config.
    """
    provider = get_embedding_provider(config)
    store = get_vector_store(config)
    top_k = config.get("retriever", {}).get("top_k", 5)
    return Retriever(provider=provider, store=store, default_top_k=top_k)
