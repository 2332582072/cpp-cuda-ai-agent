"""CLI argument parser for the C++/CUDA AI Coding Agent."""

import argparse
import json


def _cmd_help(args):
    parser = build_parser()
    parser.print_help()


def _cmd_config(args):
    from src.config import load_config, mask_sensitive

    config = load_config()
    safe = mask_sensitive(config)
    print(json.dumps(safe, indent=2, ensure_ascii=False))


def _cmd_scan(args):
    from pathlib import Path

    from src.config import load_config
    from src.parser.file_scanner import scan_directory, DEFAULT_MAX_SIZE_BYTES

    config = load_config()
    max_size = config.get("scanner", {}).get("max_file_size", DEFAULT_MAX_SIZE_BYTES)

    target = Path(args.directory)
    if not target.is_dir():
        print(f"Error: not a directory — {target}")
        return

    results = scan_directory(str(target), max_file_size=max_size)
    print(f"\nFound {len(results)} source file(s) in {target.resolve()}\n")
    for r in results:
        print(f"  {r['file_path']}")
        print(f"    language={r['language']}  lines={r['line_count']}  size={r['size_bytes']} bytes")
    print()


def _cmd_chunks(args):
    from pathlib import Path

    from src.parser.file_scanner import scan_directory
    from src.parser.chunker import chunk_files

    target = Path(args.directory)
    if not target.is_dir():
        print(f"Error: not a directory — {target}")
        return

    scanned = scan_directory(str(target))
    if not scanned:
        print("No source files found.")
        return

    chunks = chunk_files(scanned)
    print(f"\n{len(chunks)} chunk(s) from {len(scanned)} file(s) in {target.resolve()}\n")
    for c in chunks:
        tags_str = f"  [{', '.join(c['metadata']['tags'])}]" if c['metadata']['tags'] else ""
        print(f"  {c['file_path']}:{c['start_line']}-{c['end_line']}  {c['symbol_name']}  ({c['symbol_type']}){tags_str}")
    print()


_INDEX_JSON_PATH = "data/indexes/index.json"


def _cmd_index(args):
    from pathlib import Path

    from src.config import load_config
    from src.rag.retriever import build_index
    from src.rag.vector_store import InMemoryVectorStore

    config = load_config()
    target = Path(args.directory)
    if not target.is_dir():
        print(f"Error: not a directory — {target}")
        return

    print(f"Building index for: {target.resolve()}")
    print("This may take a while for large projects...\n")

    # Use custom store so we can persist it
    from src.rag.embeddings import get_embedding_provider
    provider = get_embedding_provider(config)
    store = InMemoryVectorStore()
    n = build_index(str(target), config, provider=provider, store=store)
    store.save(_INDEX_JSON_PATH)
    print(f"\nDone. {n} chunks indexed. Index saved to {_INDEX_JSON_PATH}")


def _cmd_search(args):
    from pathlib import Path

    from src.config import load_config
    from src.rag.embeddings import get_embedding_provider
    from src.rag.vector_store import InMemoryVectorStore
    from src.rag.retriever import Retriever

    config = load_config()

    store = InMemoryVectorStore()
    if Path(_INDEX_JSON_PATH).exists():
        store.load(_INDEX_JSON_PATH)
    else:
        print("No index found. Build an index first:")
        print("  python src/main.py index <project_dir>")
        return

    provider = get_embedding_provider(config)
    retriever = Retriever(provider=provider, store=store)
    print(retriever.search_formatted(args.query, top_k=5))


def _cmd_ask(args):
    from pathlib import Path

    from src.config import load_config
    from src.rag.embeddings import get_embedding_provider
    from src.rag.vector_store import InMemoryVectorStore
    from src.rag.retriever import Retriever
    from src.agent.qa import QAAgent

    config = load_config()

    store = InMemoryVectorStore()
    if Path(_INDEX_JSON_PATH).exists():
        store.load(_INDEX_JSON_PATH)
    else:
        print("No index found. Build an index first:")
        print("  python src/main.py index <project_dir>")
        return

    provider = get_embedding_provider(config)
    retriever = Retriever(provider=provider, store=store)
    agent = QAAgent(retriever=retriever, llm=None, default_top_k=5)
    print(agent.answer(args.question))


def _cmd_build(args):
    from pathlib import Path

    from src.config import load_config
    from src.tools.run_build import RunBuildInput, run_build

    config = load_config()
    timeout = args.timeout if args.timeout else config.get("build", {}).get("timeout", 60)
    working_dir = args.working_dir if hasattr(args, "working_dir") else "."
    project_root = str(Path.cwd())

    result = run_build(project_root, RunBuildInput(
        command=args.command,
        timeout=timeout,
        working_dir=working_dir,
    ))

    if result.error:
        print(f"Error: {result.error}")
    else:
        print(f"Command: {result.command}")
        print(f"Exit code: {result.returncode}")
        if result.timed_out:
            print("(timed out)")
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print("[stderr]")
            print(result.stderr)


def _cmd_analyze_build(args):
    """Analyze a build log or run a command and analyze its errors."""
    from pathlib import Path

    from src.config import load_config
    from src.rag.embeddings import get_embedding_provider
    from src.rag.vector_store import InMemoryVectorStore
    from src.rag.retriever import Retriever
    from src.tools.analyze_error import analyze_with_context, format_analysis
    from src.tools.run_build import RunBuildInput, run_build

    config = load_config()

    # Get build log: either from a file, from a command, or from --log text
    build_log = ""
    if args.log_file:
        log_path = Path(args.log_file)
        if not log_path.exists():
            print(f"Error: log file not found: {args.log_file}")
            return
        build_log = log_path.read_text(encoding="utf-8", errors="replace")
    elif args.log_text:
        build_log = args.log_text
    elif args.command:
        # Run the command and capture output
        timeout = config.get("build", {}).get("timeout", 60)
        project_root = str(Path.cwd())
        result = run_build(project_root, RunBuildInput(command=args.command, timeout=timeout))
        print(f"Command: {result.command}")
        print(f"Exit code: {result.returncode}")
        if result.error and not result.stdout and not result.stderr:
            print(f"Error: {result.error}")
            return
        build_log = result.stdout + "\n" + result.stderr
    else:
        print("Specify one of: --command, --log-file, or --log")
        return

    if not build_log.strip():
        print("No build output to analyze.")
        return

    # Try to load index for code search
    retriever = None
    if Path(_INDEX_JSON_PATH).exists():
        store = InMemoryVectorStore()
        store.load(_INDEX_JSON_PATH)
        provider = get_embedding_provider(config)
        retriever = Retriever(provider=provider, store=store)

    result = analyze_with_context(build_log, retriever=retriever)
    print(format_analysis(result))


def _cmd_doc(args):
    from pathlib import Path

    from src.config import load_config
    from src.rag.embeddings import get_embedding_provider
    from src.rag.vector_store import InMemoryVectorStore
    from src.rag.retriever import Retriever
    from src.tools.search_code import SearchCodeInput, search_code
    from src.tools.generate_doc import GenerateDocInput, generate_doc

    config = load_config()

    store = InMemoryVectorStore()
    if Path(_INDEX_JSON_PATH).exists():
        store.load(_INDEX_JSON_PATH)
    else:
        print("No index found. Build an index first:")
        print("  python src/main.py index <project_dir>")
        return

    provider = get_embedding_provider(config)
    retriever = Retriever(provider=provider, store=store)

    # Search for relevant code
    search_result = search_code(retriever, SearchCodeInput(query=args.module, top_k=10))
    if search_result.error:
        print(f"Search error: {search_result.error}")
        return

    doc_type = getattr(args, "doc_type", "module")
    doc_input = GenerateDocInput(target=args.module, related_code=search_result.results, doc_type=doc_type)
    doc_output = generate_doc(doc_input)
    print(doc_output.markdown)


def _cmd_test_suggest(args):
    from pathlib import Path

    from src.config import load_config
    from src.rag.embeddings import get_embedding_provider
    from src.rag.vector_store import InMemoryVectorStore
    from src.rag.retriever import Retriever
    from src.tools.search_code import SearchCodeInput, search_code
    from src.tools.test_suggest import TestSuggestInput, generate_test_suggestions

    config = load_config()

    store = InMemoryVectorStore()
    if Path(_INDEX_JSON_PATH).exists():
        store.load(_INDEX_JSON_PATH)
    else:
        print("No index found. Build an index first:")
        print("  python src/main.py index <project_dir>")
        return

    provider = get_embedding_provider(config)
    retriever = Retriever(provider=provider, store=store)

    search_result = search_code(retriever, SearchCodeInput(
        query=args.function_name, top_k=10, symbol_type="function",
    ))

    inp = TestSuggestInput(
        function_name=args.function_name,
        related_code=search_result.results,
    )
    output = generate_test_suggestions(inp)
    if output.error:
        print(f"Error: {output.error}")
    else:
        print(output.markdown)


def _placeholder(command: str, args):
    target = getattr(
        args,
        "directory",
        getattr(
            args,
            "query",
            getattr(
                args,
                "question",
                getattr(args, "command", getattr(args, "module", "")),
            ),
        ),
    )
    print(f"[{command}] Not yet implemented.")
    if target:
        print(f"  target: {target}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cpp-agent",
        description="C++/CUDA AI Coding Agent — code indexing, retrieval, Q&A, build analysis, and doc generation.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # help
    p = subparsers.add_parser("help", help="Show help")
    p.set_defaults(func=_cmd_help)

    # scan
    p = subparsers.add_parser("scan", help="Scan C++/CUDA project directory")
    p.add_argument("directory", help="Target project directory")
    p.set_defaults(func=_cmd_scan)

    # chunks
    p = subparsers.add_parser("chunks", help="Chunk code into semantic pieces")
    p.add_argument("directory", help="Target project directory")
    p.set_defaults(func=_cmd_chunks)

    # index
    p = subparsers.add_parser("index", help="Build vector index for a project")
    p.add_argument("directory", help="Target project directory")
    p.set_defaults(func=_cmd_index)

    # search
    p = subparsers.add_parser("search", help="Search code by natural language")
    p.add_argument("query", help="Natural language query")
    p.add_argument("--language", "-l", help="Filter by language (cuda, c++, c, cmake, markdown)")
    p.set_defaults(func=_cmd_search)

    # ask
    p = subparsers.add_parser("ask", help="Ask a question about the codebase")
    p.add_argument("question", help="Question about the code")
    p.set_defaults(func=_cmd_ask)

    # build
    p = subparsers.add_parser("build", help="Execute a build command safely")
    p.add_argument("command", help="Build command to execute")
    p.add_argument("--timeout", "-t", type=int, default=60, help="Timeout in seconds (default: 60)")
    p.add_argument("--working-dir", "-C", default=".", help="Working directory (default: project root)")
    p.set_defaults(func=_cmd_build)

    # analyze-build
    p = subparsers.add_parser("analyze-build", help="Analyze build error log with code search")
    p.add_argument("--command", "-c", help="Build command to run and analyze")
    p.add_argument("--log-file", "-f", help="Path to build error log file")
    p.add_argument("--log", "-l", dest="log_text", help="Build error log text (inline)")
    p.set_defaults(func=_cmd_analyze_build)

    # doc
    p = subparsers.add_parser("doc", help="Generate module documentation")
    p.add_argument("module", help="Module description")
    p.add_argument("--type", "-t", dest="doc_type", default="module",
                   choices=["module", "api", "readme", "debug"],
                   help="Documentation type (default: module)")
    p.set_defaults(func=_cmd_doc)

    # test-suggest
    p = subparsers.add_parser("test-suggest", help="Generate test suggestions for a function")
    p.add_argument("function_name", help="Function name to generate tests for")
    p.set_defaults(func=_cmd_test_suggest)

    # config
    p = subparsers.add_parser("config", help="Show current configuration")
    p.set_defaults(func=_cmd_config)

    return parser
