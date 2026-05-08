"""Source code Q&A agent — retrieve → LLM/structured → answer with source references.

Provides a QAAgent that always answers based on retrieved code chunks,
never fabricating function names or file paths.
"""

from typing import Dict, List, Optional

from loguru import logger

from src.rag.retriever import Retriever
from src.agent.prompts import (
    SYSTEM_PROMPT,
    QA_PROMPT_TEMPLATE,
    NO_RESULTS_TEMPLATE,
    STRUCTURED_ANSWER_TEMPLATE,
)


# ---------------------------------------------------------------------------
# Minimal LLM provider (OpenAI)
# ---------------------------------------------------------------------------

_OPENAI_IMPORT_ERROR = None
try:
    from openai import OpenAI
except ImportError:
    _OPENAI_IMPORT_ERROR = "openai package not installed. Run: pip install openai"


class LLMProvider:
    """Minimal OpenAI LLM provider for Q&A."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ):
        if _OPENAI_IMPORT_ERROR:
            raise ImportError(_OPENAI_IMPORT_ERROR)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = OpenAI(api_key=api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a response from the LLM."""
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise


# ---------------------------------------------------------------------------
# Q&A Agent
# ---------------------------------------------------------------------------

class QAAgent:
    """Source code Q&A agent that retrieves context then answers.

    Supports two modes:
    - LLM mode: calls OpenAI to generate a structured answer
    - Structured mode (no LLM): generates a well-formatted answer from
      retrieval results only — this guarantees no fabrication.
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: Optional[LLMProvider] = None,
        default_top_k: int = 5,
    ):
        self._retriever = retriever
        self._llm = llm
        self._default_top_k = default_top_k

    def answer(self, question: str, top_k: Optional[int] = None) -> str:
        """Answer a question about the codebase.

        Always retrieves context first, then either calls the LLM or
        generates a structured answer from retrieval results.
        """
        if top_k is None:
            top_k = self._default_top_k

        logger.info(f"Q&A: '{question[:80]}' (top_k={top_k})")

        # Step 1: Retrieve
        results = self._retriever.search(question, top_k=top_k)

        # Step 2: No results → explicit template
        if not results:
            logger.info("Q&A: no results found")
            return NO_RESULTS_TEMPLATE.format(question=question)

        # Step 3: Generate answer
        if self._llm:
            return self._llm_answer(question, results)
        else:
            return self._structured_answer(question, results)

    def _format_context(self, results: List[Dict]) -> str:
        """Format retrieval results as context blocks for the LLM."""
        blocks = []
        for i, r in enumerate(results, 1):
            block = (
                f"[{i}] {r['file_path']}:{r['start_line']}-{r['end_line']}\n"
                f"    符号: {r['symbol_name']}  ({r.get('symbol_type', '?')})\n"
                f"    语言: {r.get('language', '?')}  "
                f"相关度: {r.get('score', 0):.3f}\n"
                f"    代码:\n"
                f"```{r.get('language', 'cpp')}\n{r['content']}\n```"
            )
            blocks.append(block)
        return "\n\n".join(blocks)

    def _llm_answer(self, question: str, results: List[Dict]) -> str:
        """Generate answer via LLM with retrieved context."""
        context = self._format_context(results)
        prompt = QA_PROMPT_TEMPLATE.format(question=question, context=context)
        logger.info("Q&A: calling LLM for answer")
        return self._llm.generate(SYSTEM_PROMPT, prompt)

    def _structured_answer(self, question: str, results: List[Dict]) -> str:
        """Generate a structured answer purely from retrieval results.

        This mode never fabricates — every file path, function name, and
        line number comes directly from the retrieved chunks.
        """
        # Build summary from top symbols
        symbols = []
        for r in results[:5]:
            sym = f"{r['symbol_name']} ({r.get('symbol_type', '?')})"
            symbols.append(sym)

        summary_parts = [f'与"{question}"相关的代码主要涉及以下符号：']
        summary_parts.append("、".join(symbols))
        summary = "".join(summary_parts) + "。"

        # Build location list
        loc_lines = []
        for r in results:
            tags = r.get("metadata", {}).get("tags", [])
            tags_str = f" [{', '.join(tags)}]" if tags else ""
            loc_lines.append(
                f"- `{r['file_path']}:{r['start_line']}-{r['end_line']}`，"
                f"函数/符号：`{r['symbol_name']}`"
                f"（{r.get('symbol_type', '?')}）"
                f"  相关度: {r.get('score', 0):.3f}{tags_str}"
            )
        locations = "\n".join(loc_lines)

        # Build analysis from retrieved content
        analysis_parts = []
        for r in results[:5]:
            content_preview = r["content"][:300]
            analysis_parts.append(
                f"**{r['symbol_name']}** "
                f"({r['file_path']}:{r['start_line']}-{r['end_line']})：\n"
                f"```{r.get('language', 'cpp')}\n{content_preview}\n```"
            )
        analysis = "\n\n".join(analysis_parts)

        return STRUCTURED_ANSWER_TEMPLATE.format(
            summary=summary,
            locations=locations,
            analysis=analysis,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_qa_agent(config: Dict) -> QAAgent:
    """Create a QAAgent from configuration.

    Config keys used:
        embedding.*  — for the embedding provider
        vector_store.* — for the vector store
        retriever.*  — for top_k default
        llm.*        — for LLM provider (optional; falls back to structured mode)
        api_key.openai — OpenAI API key
    """
    from src.rag.embeddings import get_embedding_provider
    from src.rag.vector_store import get_vector_store
    from src.rag.retriever import Retriever

    provider = get_embedding_provider(config)
    store = get_vector_store(config)
    top_k = config.get("retriever", {}).get("top_k", 5)
    retriever = Retriever(provider=provider, store=store, default_top_k=top_k)

    llm = None
    llm_cfg = config.get("llm", {})
    if llm_cfg.get("provider") == "openai":
        openai_key = config.get("api_key", {}).get("openai", "")
        if openai_key:
            llm = LLMProvider(
                api_key=openai_key,
                model=llm_cfg.get("model", "gpt-4o"),
                temperature=llm_cfg.get("temperature", 0.1),
                max_tokens=llm_cfg.get("max_tokens", 2048),
            )
        else:
            logger.info("No OpenAI API key configured — using structured mode (no LLM)")

    return QAAgent(retriever=retriever, llm=llm, default_top_k=top_k)
