# Project Statistics

## Code Scale

| Metric | Value |
|--------|-------|
| Source files (src/) | 24 |
| Source lines | 4,379 |
| Test files (tests/) | 8 |
| Test lines | 2,362 |
| Total lines | 6,741 |
| Test/Source ratio | 0.54 |

## Source File Breakdown

| File | Lines | Module |
|------|-------|--------|
| `src/tools/generate_doc.py` | 704 | Doc generation (4 types) |
| `src/tools/test_suggest.py` | 450 | Test suggestion generation |
| `src/parser/chunker.py` | 398 | Semantic code chunking |
| `src/cli.py` | 387 | 14-command CLI |
| `src/tools/analyze_error.py` | 385 | Error parsing + 20 heuristics |
| `src/rag/vector_store.py` | 363 | In-memory vector store |
| `src/agent/tools.py` | 322 | Tool registry (7 tools) |
| `src/rag/embeddings.py` | 235 | Embedding provider |
| `src/agent/qa.py` | 220 | Q&A agent |
| `src/tools/run_build.py` | 205 | Secure build executor |
| `src/rag/retriever.py` | 186 | RAG retriever |
| `src/parser/file_scanner.py` | 135 | File scanner |
| `src/agent/prompts.py` | 95 | System prompts |
| `src/tools/read_file.py` | 90 | File reader |
| `src/config.py` | 64 | Config manager |
| `src/tools/search_code.py` | 62 | Code search wrapper |
| `src/utils/logger.py` | 41 | Logger setup |
| `src/main.py` | 37 | Entry point |

## Test File Breakdown

| File | Lines | Tests |
|------|-------|-------|
| `tests/test_tools.py` | 1,025 | 109 |
| `tests/test_qa.py` | 297 | 29 |
| `tests/test_chunker.py` | 248 | 24 |
| `tests/test_retriever.py` | 225 | 17 |
| `tests/test_vector_store.py` | 223 | 17 |
| `tests/test_scanner.py` | 153 | 14 |
| `tests/test_embeddings.py` | 95 | 14 |
| `tests/test_config.py` | 96 | 12 |

## Test Results

```
239 passed, 1 skipped, 1 warning in 12.36s
```

Skipped: `TestLLMProvider::test_llm_mode_with_valid_key` — requires OpenAI API key

## Test Distribution by Module

| Module | Tests |
|--------|-------|
| Tool registry + 7 tools | 109 |
| QA agent | 29 |
| Code chunker | 24 |
| Retriever | 17 |
| Vector store | 17 |
| File scanner | 14 |
| Embedding provider | 14 |
| Config | 12 |
| **Total** | **239 passed** |

## Milestone Completion

| M | Name | Status |
|---|------|--------|
| M0 | Project scaffold | Done |
| M1 | File scanner | Done |
| M2 | Code chunker (tag detection, symbol extraction) | Done |
| M3 | Embedding provider (OpenAI + mock) | Done |
| M4 | Vector store (cosine similarity, filtering) | Done |
| M5 | RAG retriever (build_index, search) | Done |
| M6 | Config management (env override, mask) | Done |
| M7 | QA agent (LLM + structured modes) | Done |
| M8 | Tool registry + search_code, read_file, run_build, analyze_error, generate_doc | Done |
| M9 | Build security hardening (whitelist, blacklist, sandbox, timeout) | Done |
| M10 | Build error deep analysis (20 heuristics) | Done |
| M11 | Doc generation (module/api/readme/debug) | Done |
| M12 | Test suggestion generation | Done |
| M13 | Demo preparation | Done |
| M14 | Final output | Done |
