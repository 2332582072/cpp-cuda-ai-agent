# Architecture Overview

## System Layers

```
CLI (src/cli.py)
    |
    v
CLI Commands (index, search, ask, build, analyze-build, doc, test-suggest, ...)
    |
    +---> RAG Pipeline (src/rag/)
    |       |-- embeddings.py      Embedding provider (OpenAI / mock)
    |       |-- vector_store.py    In-memory cosine-similarity store
    |       +-- retriever.py       Search + filter + build_index
    |
    +---> Agent Framework (src/agent/)
    |       |-- tools.py           Tool registry + dispatcher
    |       |-- qa.py              Q&A agent (LLM / structured)
    |       +-- prompts.py         System prompts (anti-fabrication)
    |
    +---> Tools (src/tools/)
    |       |-- search_code.py     Code search wrapper
    |       |-- read_file.py       Sandboxed file reader
    |       |-- run_build.py       Secure build executor
    |       |-- analyze_error.py   Error parser + 20 heuristics
    |       |-- generate_doc.py    4-type doc generator
    |       +-- test_suggest.py    Test case auto-generator
    |
    +---> Parser (src/parser/)
    |       |-- file_scanner.py    C++/CUDA file discovery
    |       +-- chunker.py         Semantic chunking + tag detection
    |
    +---> Config (src/config.py)
            Environment variable override + YAML config loading
```

## Data Flow

```
User CLI Command
    |
    v
cli.py dispatch (_cmd_xxx)
    |
    v
ToolContext { retriever, project_root, config }
    |
    v
execute_tool(name, params, context)
    |
    v
_tool_xxx(context, params) -> Dict result
```

## Key Design Decisions

### 1. Graceful Degradation
- OpenAI API unavailable → Mock embedding provider (deterministic vectors)
- ChromaDB unavailable → In-memory vector store
- LLM unavailable → Structured answer mode (no fabrication)

### 2. Security Model (Build Executor)
- **Whitelist**: Only cmake, make, ninja, gcc, g++, nvcc, clang, clang++, python, msbuild, cl, nvidia-smi
- **Blacklist regex**: Blocks rm, sudo, chmod, curl, wget, ssh, docker, reboot, shutdown, pip install, apt, etc.
- **Redirect guard**: Blocks `>` and `>>` (allows `2>&1`)
- **Sandbox**: Working directory restricted to project root
- **Timeout**: Configurable (default 60s)

### 3. Anti-Fabrication
- Structured QA mode generates answers purely from retrieved code chunks
- All outputs include source file:line references
- Uncertainty section flags limitations

### 4. Error Analysis Heuristics (20 rules)
- Compiler errors: missing `;`, undeclared variable, type mismatch → risk level
- Linker errors: undefined reference, missing library → risk level + fix suggestions
- CMake errors: missing source, syntax error → specific fix actions
- Runtime errors: segfault, CUDA error, OOM → context search triggers

## Tool I/O Pattern

Each tool follows:
```python
@dataclass
class ToolInput:
    param1: Type
    param2: Type = default

@dataclass
class ToolOutput:
    result: Type
    error: Optional[str] = None

def tool_fn(context: ToolContext, input: ToolInput) -> ToolOutput:
    ...
```

## CLI Command → Tool Mapping

| CLI Command | Tool(s) Involved |
|-------------|-----------------|
| `index` | Retriever.build_index |
| `search` | search_code |
| `ask` | search_code → QAAgent.answer |
| `build` | run_build |
| `analyze-build` | analyze_error + search_code |
| `doc` | search_code → generate_doc |
| `test-suggest` | search_code → generate_test_suggestions |
