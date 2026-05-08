# C++/CUDA AI Coding Agent

AI-powered coding assistant for C++/CUDA codebases — code indexing, semantic retrieval, Q&A, build analysis, documentation generation, and test suggestion.

## Quick Start

```bash
# Install
pip install -e .

# Index a project
python -m src.main index examples/sample_cuda_project

# Ask a question
python -m src.main ask "FFT pipeline的数据流是怎样的？"

# Analyze build errors
python -m src.main analyze-build --command "cmake --build build"

# Generate documentation
python -m src.main doc "CUDA FFT Pipeline" --type module

# Generate test suggestions
python -m src.main test-suggest run_fft_pipeline
```

## CLI Commands (14)

| Command | Description |
|---------|-------------|
| `help` | Show help |
| `scan <dir>` | Scan C++/CUDA project directory |
| `chunks <dir>` | Chunk code into semantic pieces |
| `index <dir>` | Build vector index for a project |
| `search <query>` | Search code by natural language |
| `ask <question>` | Ask a question about the codebase |
| `build <cmd>` | Execute a build command safely |
| `analyze-build` | Analyze build error log with code search |
| `doc <module>` | Generate module documentation |
| `test-suggest <fn>` | Generate test suggestions for a function |
| `config` | Show current configuration |

## Agent Tools (7)

| Tool | Description |
|------|-------------|
| `search_code` | Semantic code search over indexed codebase |
| `read_file` | Read source file content with line ranges |
| `run_build` | Execute build commands with security sandbox |
| `analyze_error` | Parse compiler/linker/cmake error logs |
| `analyze_build` | Deep error analysis with code context search |
| `generate_doc` | Generate docs (module/api/readme/debug) |
| `test_suggest` | Auto-generate test cases with boundary/concurrency analysis |

## Architecture

```
src/
├── parser/          # File scanner + semantic chunker
│   ├── file_scanner.py    # C++/CUDA file discovery
│   └── chunker.py         # Semantic code chunking with tag detection
├── rag/             # Retrieval-Augmented Generation
│   ├── embeddings.py      # Embedding provider (OpenAI / mock fallback)
│   ├── vector_store.py    # In-memory vector store with cosine similarity
│   └── retriever.py       # Search with filtering + index builder
├── tools/           # Agent tools (I/O schemas + logic)
│   ├── search_code.py     # Code search wrapper
│   ├── read_file.py        # Sandboxed file reader
│   ├── run_build.py        # Secure build executor
│   ├── analyze_error.py    # Error parser + 20 heuristic rules
│   ├── generate_doc.py     # 4-type doc generator
│   └── test_suggest.py     # Test case auto-generator
├── agent/           # Agent framework
│   ├── tools.py           # Tool registry + dispatcher
│   ├── qa.py              # Q&A agent (LLM + structured modes)
│   └── prompts.py         # System prompts with anti-fabrication rules
├── cli.py           # 14-command CLI interface
├── config.py        # Configuration management
└── main.py          # Entry point
```

## Key Features

- **Zero fabrication**: Structured answer mode generates responses purely from indexed code
- **Graceful degradation**: OpenAI→mock fallback for embedding, Chroma→in-memory for vector storage
- **Build security**: Regex-based command whitelist + blocked pattern matching + working directory sandboxing + timeout
- **20 error heuristics**: Maps compiler/linker/cmake/runtime errors to causes, suggestions, and risk levels
- **4 doc types**: module (模块说明), api (接口文档), readme (README片段), debug (调试说明)
- **Auto test generation**: Normal/boundary/error/concurrency test cases from function signatures and code analysis

## Project Stats

| Metric | Value |
|--------|-------|
| Source files | 24 |
| Source lines | 4,379 |
| Test files | 8 |
| Test lines | 2,362 |
| Test count | 240 (239 passed, 1 skipped) |
| Milestones | M0–M14 complete |

## Dependencies

- Python >= 3.10
- loguru, pyyaml, tiktoken, click
- Optional: openai (for real embeddings), chromadb (for persistent vector store), langgraph/langchain (for LLM agent mode)

## Documentation

- [Architecture Overview](docs/architecture.md) — system layers, data flow, design decisions
- [Project Statistics](docs/project_stats.md) — code scale, test coverage, milestone completion
- [Demo Samples](docs/demo_samples.md) — 7 end-to-end usage examples with output

## License

MIT
