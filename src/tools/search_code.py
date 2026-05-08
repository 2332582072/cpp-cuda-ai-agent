"""Search code tool — retrieves relevant code chunks via RAG."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from loguru import logger

from src.rag.retriever import Retriever


@dataclass
class SearchCodeInput:
    """Input schema for the search_code tool."""

    query: str
    top_k: int = 5
    language: Optional[str] = None
    symbol_type: Optional[str] = None
    file_path: Optional[str] = None


@dataclass
class SearchCodeOutput:
    """Output schema for the search_code tool."""

    query: str
    result_count: int
    results: List[Dict] = field(default_factory=list)
    error: Optional[str] = None


def search_code(retriever: Retriever, input_data: SearchCodeInput) -> SearchCodeOutput:
    """Search indexed code chunks by natural language query.

    Args:
        retriever: A configured Retriever instance.
        input_data: Search parameters (query, top_k, filters).

    Returns:
        SearchCodeOutput with results and metadata.
    """
    logger.info(f"Tool: search_code query='{input_data.query[:60]}' top_k={input_data.top_k}")

    if not input_data.query.strip():
        return SearchCodeOutput(query=input_data.query, result_count=0, error="Empty query")

    try:
        results = retriever.search(
            query=input_data.query,
            top_k=input_data.top_k,
            language=input_data.language,
            symbol_type=input_data.symbol_type,
            file_path=input_data.file_path,
        )
        return SearchCodeOutput(
            query=input_data.query,
            result_count=len(results),
            results=results,
        )
    except Exception as e:
        logger.error(f"search_code failed: {e}")
        return SearchCodeOutput(query=input_data.query, result_count=0, error=str(e))
