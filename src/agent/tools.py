"""Agent tool registry and dispatcher.

Maps tool names to implementations and provides descriptions for the LLM.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

from src.rag.retriever import Retriever


# ---------------------------------------------------------------------------
# Shared context passed to all tools
# ---------------------------------------------------------------------------

@dataclass
class ToolContext:
    """Shared context available to all tools during execution."""

    retriever: Optional[Retriever] = None
    project_root: str = "."
    config: Optional[Dict] = None


# ---------------------------------------------------------------------------
# Tool execution helpers
# ---------------------------------------------------------------------------

def _tool_search_code(context: ToolContext, params: Dict) -> Dict:
    from src.tools.search_code import SearchCodeInput, search_code

    inp = SearchCodeInput(
        query=params.get("query", ""),
        top_k=params.get("top_k", 5),
        language=params.get("language"),
        symbol_type=params.get("symbol_type"),
        file_path=params.get("file_path"),
    )
    result = search_code(context.retriever, inp)
    return {
        "result_count": result.result_count,
        "results": result.results,
        "error": result.error,
    }


def _tool_read_file(context: ToolContext, params: Dict) -> Dict:
    from src.tools.read_file import ReadFileInput, read_file

    inp = ReadFileInput(
        file_path=params.get("file_path", ""),
        start_line=params.get("start_line"),
        end_line=params.get("end_line"),
    )
    result = read_file(context.project_root, inp)
    return {
        "file_path": result.file_path,
        "content": result.content,
        "total_lines": result.total_lines,
        "start_line": result.start_line,
        "end_line": result.end_line,
        "error": result.error,
    }


def _tool_run_build(context: ToolContext, params: Dict) -> Dict:
    from src.tools.run_build import RunBuildInput, run_build

    inp = RunBuildInput(
        command=params.get("command", ""),
        timeout=params.get("timeout", 60),
        working_dir=params.get("working_dir", "."),
    )
    result = run_build(context.project_root, inp)
    return {
        "command": result.command,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "timed_out": result.timed_out,
        "error": result.error,
    }


def _tool_analyze_error(context: ToolContext, params: Dict) -> Dict:
    from src.tools.analyze_error import AnalyzeErrorInput, analyze_error

    inp = AnalyzeErrorInput(build_log=params.get("build_log", ""))
    result = analyze_error(inp)
    return {
        "error_count": result.error_count,
        "errors": result.errors,
        "summary": result.summary,
        "error": result.error,
    }


def _tool_analyze_build(context: ToolContext, params: Dict) -> Dict:
    """Analyze build errors with code search and fix suggestions."""
    from src.tools.analyze_error import analyze_with_context, format_analysis

    build_log = params.get("build_log", "")
    result = analyze_with_context(build_log, retriever=context.retriever)

    return {
        "error_count": result.error_count,
        "summary": result.summary,
        "formatted": format_analysis(result),
        "entries": [
            {
                "error_type": e.error_type,
                "severity": e.severity,
                "file_path": e.file_path,
                "line": e.line,
                "column": e.column,
                "message": e.message,
                "possible_causes": e.possible_causes,
                "suggestions": e.suggestions,
                "risk_level": e.risk_level,
                "needs_more_context": e.needs_more_context,
                "related_code": e.related_code,
            }
            for e in result.entries
        ],
        "error": result.error,
    }


def _tool_generate_doc(context: ToolContext, params: Dict) -> Dict:
    from src.tools.generate_doc import GenerateDocInput, generate_doc

    inp = GenerateDocInput(
        target=params.get("target", ""),
        related_code=params.get("related_code", []),
        doc_type=params.get("doc_type", "module"),
    )
    result = generate_doc(inp)
    return {
        "target": result.target,
        "doc_type": result.doc_type,
        "markdown": result.markdown,
        "error": result.error,
    }


def _tool_test_suggest(context: ToolContext, params: Dict) -> Dict:
    from src.tools.test_suggest import TestSuggestInput, generate_test_suggestions
    from src.tools.search_code import SearchCodeInput, search_code

    function_name = params.get("function_name", "")
    if not function_name:
        return {"function_name": "", "markdown": "", "error": "Empty function name"}

    related_code = params.get("related_code", [])
    if not related_code and context.retriever:
        search_result = search_code(context.retriever, SearchCodeInput(
            query=function_name,
            top_k=10,
            symbol_type="function",
        ))
        related_code = search_result.results

    inp = TestSuggestInput(function_name=function_name, related_code=related_code)
    result = generate_test_suggestions(inp)
    return {
        "function_name": result.function_name,
        "markdown": result.markdown,
        "error": result.error,
    }


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

ToolFn = Callable[[ToolContext, Dict], Dict]


@dataclass
class ToolInfo:
    """Metadata for a registered tool."""

    name: str
    description: str
    input_schema: str
    fn: ToolFn


def _build_registry() -> Dict[str, ToolInfo]:
    """Build the tool registry with all available tools."""
    return {
        "search_code": ToolInfo(
            name="search_code",
            description="检索相关代码块。根据自然语言查询在已索引的代码库中搜索相关源码片段。",
            input_schema=(
                "query (str, required): 自然语言查询，如 'UDP 接收流程'\n"
                "top_k (int, optional): 返回结果数量，默认 5\n"
                "language (str, optional): 按语言过滤，如 'cuda', 'c++', 'c'\n"
                "symbol_type (str, optional): 按符号类型过滤，如 'function', 'kernel', 'class'\n"
                "file_path (str, optional): 按文件路径子串过滤"
            ),
            fn=_tool_search_code,
        ),
        "read_file": ToolInfo(
            name="read_file",
            description="读取源文件内容。可指定行号范围读取文件的特定部分。",
            input_schema=(
                "file_path (str, required): 相对于项目根目录的文件路径，如 'src/main.cu'\n"
                "start_line (int, optional): 起始行号（1-based），默认从第一行开始\n"
                "end_line (int, optional): 结束行号（1-based），默认到文件末尾"
            ),
            fn=_tool_read_file,
        ),
        "run_build": ToolInfo(
            name="run_build",
            description="执行编译命令。支持 cmake、make、ninja、gcc、g++、nvcc 等。",
            input_schema=(
                "command (str, required): 编译命令，如 'cmake --build build'\n"
                "timeout (int, optional): 超时秒数，默认 60\n"
                "working_dir (str, optional): 工作目录，默认项目根目录"
            ),
            fn=_tool_run_build,
        ),
        "analyze_error": ToolInfo(
            name="analyze_error",
            description="分析编译错误日志。解析 gcc/g++/nvcc/CMake 错误输出。",
            input_schema=(
                "build_log (str, required): 编译错误日志文本"
            ),
            fn=_tool_analyze_error,
        ),
        "analyze_build": ToolInfo(
            name="analyze_build",
            description="深度分析编译错误。解析错误日志，检索相关源码，给出可能原因和修改建议。",
            input_schema=(
                "build_log (str, required): 编译错误日志文本（包含完整 stdout/stderr）"
            ),
            fn=_tool_analyze_build,
        ),
        "generate_doc": ToolInfo(
            name="generate_doc",
            description="生成模块文档。根据检索到的代码块生成 Markdown 格式的文档。支持类型：module（模块说明）、api（接口文档）、readme（README片段）、debug（调试说明）。",
            input_schema=(
                "target (str, required): 目标描述，如 'CUDA FFT 模块'\n"
                "related_code (list, required): 相关代码块列表（通常来自 search_code 结果）\n"
                "doc_type (str, optional): 文档类型 — module, api, readme, debug。默认 module"
            ),
            fn=_tool_generate_doc,
        ),
        "test_suggest": ToolInfo(
            name="test_suggest",
            description="生成测试建议。分析函数签名和代码内容，自动生成正常路径、边界条件、异常路径和并发/资源释放测试用例。",
            input_schema=(
                "function_name (str, required): 函数名称，用于检索和生成测试建议\n"
                "related_code (list, optional): 相关代码块列表（通常来自 search_code 结果）"
            ),
            fn=_tool_test_suggest,
        ),
    }


TOOL_REGISTRY: Dict[str, ToolInfo] = _build_registry()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def execute_tool(name: str, params: Dict, context: ToolContext) -> Dict:
    """Execute a tool by name with the given parameters.

    Args:
        name: Tool name (must exist in TOOL_REGISTRY).
        params: Tool-specific input parameters.
        context: Shared execution context (retriever, project_root, etc.).

    Returns:
        Tool output as a dict (may contain an "error" key on failure).

    Raises:
        ValueError: If the tool name is unknown.
    """
    if name not in TOOL_REGISTRY:
        available = ", ".join(TOOL_REGISTRY.keys())
        msg = f"Unknown tool: {name}. Available: {available}"
        logger.warning(msg)
        raise ValueError(msg)

    info = TOOL_REGISTRY[name]
    logger.info(f"Executing tool: {name}")
    try:
        result = info.fn(context, params)
        logger.debug(f"Tool {name} completed")
        return result
    except Exception as e:
        logger.error(f"Tool {name} execution failed: {e}")
        return {"error": str(e)}


def get_tool_descriptions() -> str:
    """Get all tool descriptions formatted for inclusion in an LLM system prompt."""
    lines = []
    for name, info in TOOL_REGISTRY.items():
        lines.append(f"### {name}")
        lines.append(f"描述: {info.description}")
        lines.append(f"输入参数:")
        for param_line in info.input_schema.split("\n"):
            lines.append(f"  {param_line}")
        lines.append("")
    return "\n".join(lines)


def get_tool_names() -> List[str]:
    """Return the list of available tool names."""
    return list(TOOL_REGISTRY.keys())


def get_tool_info(name: str) -> Optional[ToolInfo]:
    """Get info for a specific tool, or None if not found."""
    return TOOL_REGISTRY.get(name)
