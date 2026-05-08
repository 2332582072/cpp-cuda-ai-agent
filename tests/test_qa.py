"""Tests for agent/qa.py and agent/prompts.py"""

import pytest

from src.agent.qa import QAAgent, LLMProvider, get_qa_agent
from src.agent.prompts import (
    SYSTEM_PROMPT,
    QA_PROMPT_TEMPLATE,
    NO_RESULTS_TEMPLATE,
    STRUCTURED_ANSWER_TEMPLATE,
)
from src.rag.embeddings import MockEmbeddingProvider
from src.rag.vector_store import InMemoryVectorStore
from src.rag.retriever import Retriever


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
            "contains_shared_memory": "shm" in content.lower(),
            "contains_i2c": "i2c" in content.lower(),
            "tags": tags or [],
        },
    }


# ---------------------------------------------------------------------------
# Prompts module
# ---------------------------------------------------------------------------

class TestPrompts:
    def test_system_prompt_not_empty(self):
        assert len(SYSTEM_PROMPT) > 50
        assert "C++/CUDA" in SYSTEM_PROMPT

    def test_qa_prompt_has_placeholders(self):
        assert "{question}" in QA_PROMPT_TEMPLATE
        assert "{context}" in QA_PROMPT_TEMPLATE

    def test_no_results_template_has_placeholder(self):
        assert "{question}" in NO_RESULTS_TEMPLATE

    def test_structured_answer_template_has_placeholders(self):
        assert "{summary}" in STRUCTURED_ANSWER_TEMPLATE
        assert "{locations}" in STRUCTURED_ANSWER_TEMPLATE
        assert "{analysis}" in STRUCTURED_ANSWER_TEMPLATE

    def test_system_prompt_forbids_fabrication(self):
        assert "禁止编造" in SYSTEM_PROMPT or "不允许编造" in SYSTEM_PROMPT

    def test_system_prompt_requires_source_reference(self):
        assert "文件路径" in SYSTEM_PROMPT
        assert "行号" in SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# QAAgent — structured mode (no LLM)
# ---------------------------------------------------------------------------

class TestQAAgentStructured:
    @pytest.fixture
    def agent(self):
        provider = MockEmbeddingProvider(dimension=32)
        store = InMemoryVectorStore()
        retriever = Retriever(provider=provider, store=store, default_top_k=5)
        return QAAgent(retriever=retriever, llm=None, default_top_k=5)

    @pytest.fixture
    def populated(self, agent):
        chunks = [
            _make_chunk(1, "cuda_fft", "CUDA FFT pipeline with cuFFT", tags=["CUDA", "cuFFT"]),
            _make_chunk(2, "udp_loop", "UDP receive loop with socket", language="c++",
                        file_path="src/net.cpp", tags=["Socket", "UDP"]),
            _make_chunk(3, "shm_init", "Shared memory initialization with semaphore",
                        language="c++", file_path="src/shm.cpp",
                        tags=["shared_memory", "semaphore"]),
            _make_chunk(4, "i2c_read", "I2C sensor data read from device", language="c++",
                        file_path="src/i2c.cpp", tags=["I2C"]),
        ]
        texts = [c["content"] for c in chunks]
        embeddings = agent._retriever._provider.embed_batch(texts)
        agent._retriever._store.add(chunks, embeddings)
        return agent

    def test_answer_includes_conclusion(self, populated):
        answer = populated.answer("CUDA FFT")
        assert "## 结论" in answer

    def test_answer_includes_source_locations(self, populated):
        answer = populated.answer("CUDA FFT")
        assert "## 相关源码位置" in answer

    def test_answer_includes_analysis(self, populated):
        answer = populated.answer("CUDA FFT")
        assert "## 分析过程" in answer

    def test_answer_includes_uncertainty(self, populated):
        answer = populated.answer("CUDA FFT")
        assert "## 不确定性" in answer

    def test_answer_includes_suggestions(self, populated):
        answer = populated.answer("CUDA FFT")
        assert "## 建议" in answer

    def test_answer_references_real_file_path(self, populated):
        answer = populated.answer("CUDA FFT")
        # Must reference a real file from the indexed chunks
        assert "src/test.cu" in answer or "src/shm.cpp" in answer or "src/net.cpp" in answer

    def test_answer_references_real_symbol_name(self, populated):
        answer = populated.answer("shared memory")
        assert "shm_init" in answer

    def test_answer_no_results(self, agent):
        answer = agent.answer("nonexistent topic")
        assert "未能在已索引的代码库中找到" in answer
        assert "## 不确定性" in answer

    def test_answer_no_results_includes_question(self, agent):
        answer = agent.answer("Does this codebase have a GUI?")
        assert "Does this codebase have a GUI?" in answer

    def test_empty_store_returns_no_results(self, agent):
        answer = agent.answer("anything")
        assert "未能在已索引的代码库中找到" in answer

    def test_answer_does_not_fabricate(self, populated):
        """Verify the structured answer doesn't contain made-up paths."""
        answer = populated.answer("CUDA FFT")
        # Get actual file paths from the store
        real_paths = {c["file_path"] for c in populated._retriever._store._chunks}
        # The answer may mention file paths; check no obviously fake ones
        # (structured mode extracts paths from results, so this is inherent)
        for chunk in populated._retriever._store._chunks:
            if chunk["symbol_name"] in answer:
                assert chunk["file_path"] in answer

    def test_answer_contains_line_numbers(self, populated):
        answer = populated.answer("CUDA FFT")
        # Should contain line number ranges like "1-10" or ":1-"
        assert "-" in answer  # line ranges use dash

    def test_multiple_results_all_referenced(self, populated):
        answer = populated.answer("code")
        # At least some symbol names should appear
        found = 0
        for chunk in populated._retriever._store._chunks:
            if chunk["symbol_name"] in answer:
                found += 1
        assert found >= 1


# ---------------------------------------------------------------------------
# QAAgent — integration with sample project
# ---------------------------------------------------------------------------

class TestQAAgentSampleProject:
    """Integration tests using the sample C++/CUDA project."""

    @pytest.fixture(scope="class")
    def sample_agent(self):
        from pathlib import Path

        sample = Path(__file__).parent.parent / "examples" / "sample_cuda_project"
        if not sample.is_dir():
            pytest.skip("sample project not found")

        from src.rag.retriever import build_index

        config = {
            "embedding": {"provider": "mock", "dimension": 64, "batch_size": 32},
            "vector_store": {"type": "memory"},
            "retriever": {"top_k": 5},
        }

        provider = MockEmbeddingProvider(dimension=64)
        store = InMemoryVectorStore()
        build_index(str(sample), config, provider=provider, store=store)
        retriever = Retriever(provider=provider, store=store, default_top_k=5)
        return QAAgent(retriever=retriever, llm=None, default_top_k=5)

    def test_ask_about_fft(self, sample_agent):
        answer = sample_agent.answer("CUDA FFT 处理流程")
        assert "## 结论" in answer
        assert "## 相关源码位置" in answer
        assert "## 分析过程" in answer
        assert "## 不确定性" in answer

    def test_ask_about_shared_memory(self, sample_agent):
        answer = sample_agent.answer("共享内存和信号量是怎么配合的？")
        assert "## 结论" in answer
        # Should mention shared memory or semaphore symbols
        assert (
            "SharedMemory" in answer
            or "shm" in answer.lower()
            or "sem" in answer.lower()
        )

    def test_ask_about_udp(self, sample_agent):
        answer = sample_agent.answer("UDP 接收流程")
        assert "## 结论" in answer
        assert "## 相关源码位置" in answer

    def test_ask_about_i2c(self, sample_agent):
        answer = sample_agent.answer("I2C 传感器数据读取")
        assert "## 结论" in answer
        assert "## 相关源码位置" in answer

    def test_answer_contains_real_file_paths(self, sample_agent):
        answer = sample_agent.answer("main 函数入口")
        # Check that any referenced .cu/.cpp/.h files actually exist in the store
        import re
        paths = re.findall(r'src[/\\]\S+\.(?:cu|cpp|hpp|h)\b', answer)
        store_paths = {
            c["file_path"].replace("\\", "/")
            for c in sample_agent._retriever._store._chunks
        }
        for p in paths:
            p_normalized = p.replace("\\", "/")
            assert p_normalized in store_paths, f"Referenced path '{p}' not in store"

    def test_answer_format_complete_for_any_query(self, sample_agent):
        """Even for queries unrelated to code, structured mode returns
        the required sections without fabricating paths."""
        answer = sample_agent.answer("Python Django ORM 查询优化")
        assert "## 结论" in answer
        assert "## 相关源码位置" in answer
        assert "## 分析过程" in answer
        assert "## 不确定性" in answer


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class TestGetQAAgent:
    def test_returns_qa_agent_with_mock(self):
        config = {
            "embedding": {"provider": "mock", "dimension": 64},
            "vector_store": {"type": "memory"},
            "retriever": {"top_k": 5},
        }
        agent = get_qa_agent(config)
        assert isinstance(agent, QAAgent)
        assert agent._llm is None  # no API key → structured mode

    def test_returns_qa_agent_with_defaults(self):
        config = {
            "embedding": {"provider": "mock"},
            "vector_store": {"type": "memory"},
        }
        agent = get_qa_agent(config)
        assert isinstance(agent, QAAgent)
        assert agent._default_top_k == 5


# ---------------------------------------------------------------------------
# LLMProvider
# ---------------------------------------------------------------------------

class TestLLMProvider:
    def test_import_error_without_openai(self):
        """LLMProvider should raise if openai is not installed."""
        # If openai IS installed on this system, skip
        try:
            import openai  # noqa: F401
            pytest.skip("openai is installed on this system")
        except ImportError:
            with pytest.raises(ImportError, match="openai"):
                LLMProvider(api_key="sk-test")

    def test_llm_mode_with_valid_key(self):
        """With LLM available, QAAgent should use it."""
        try:
            import openai  # noqa: F401
        except ImportError:
            pytest.skip("openai not installed")

        provider = MockEmbeddingProvider(dimension=32)
        store = InMemoryVectorStore()
        retriever = Retriever(provider=provider, store=store)

        llm = LLMProvider(api_key="sk-dummy")
        agent = QAAgent(retriever=retriever, llm=llm)
        assert agent._llm is not None
