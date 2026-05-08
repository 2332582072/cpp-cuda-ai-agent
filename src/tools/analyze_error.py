"""Analyze build error tool — parses compiler error logs and suggests fixes.

Supports: gcc, g++, nvcc, CMake error formats.
When a retriever is available, searches indexed code for error locations.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from loguru import logger

# ---------------------------------------------------------------------------
# Error parsing patterns
# ---------------------------------------------------------------------------

_ERROR_PATTERNS: List[tuple] = [
    # nvcc / gcc format: "file.cu:120:5: error: message"
    (re.compile(r"^(.+?):(\d+):(\d+):\s*(fatal )?(error|warning|note):\s*(.+)", re.MULTILINE), "compiler"),
    # Linker errors: "undefined reference to `X'"
    (re.compile(r"undefined reference to [`'](\w+)", re.IGNORECASE), "linker"),
    # CMake errors
    (re.compile(r"CMake Error at (.+?):(\d+)\s*(\((\w+)\))?:\s*(.+)", re.MULTILINE), "cmake"),
    # Multiple definition
    (re.compile(r"multiple definition of [`'](\w+)", re.IGNORECASE), "linker"),
    # Cannot find -lXXX
    (re.compile(r"cannot find -l(\S+)", re.IGNORECASE), "linker"),
    # No such file or directory
    (re.compile(r"(fatal error:|No such file or directory).*?([^\s]+\.[a-z]+)", re.IGNORECASE), "file"),
    # Runtime errors
    (re.compile(r"(Segmentation fault|segfault|SIGSEGV|core dumped)", re.IGNORECASE), "runtime"),
    (re.compile(r"(out of memory|OOM|CUDA error|assertion failed)", re.IGNORECASE), "runtime"),
]

# ---------------------------------------------------------------------------
# Cause / suggestion heuristics
# ---------------------------------------------------------------------------

_CAUSE_RULES = [
    # (regex on message, (possible_causes), (suggestions), risk_level)
    (r"expected\s+['\"][;,]", "缺少分号或逗号", "在指示位置添加缺失的标点符号", "low"),
    (r"expected\s+['\"]\}", "大括号不匹配，可能缺少 }", "检查附近代码块的括号配对", "low"),
    (r"expected\s+['\"]\)", "括号不匹配，可能缺少 )", "检查函数调用或表达式的括号配对", "low"),
    (r"was not declared in this scope", "未声明的标识符，可能缺少 #include 或拼写错误", "检查是否包含了正确的头文件，确认变量/函数名拼写正确", "medium"),
    (r"undeclared\s+identifier", "使用了未声明的标识符", "检查变量声明，确认头文件已包含", "medium"),
    (r"undefined reference to", "链接时找不到符号定义，可能缺少库链接或实现文件", "检查 CMakeLists.txt 中是否链接了必要的库，确认函数有实现", "high"),
    (r"cannot find -l", "找不到指定的库文件", "确认库已安装，检查库路径是否正确配置", "high"),
    (r"multiple definition of", "同一个符号被多次定义", "检查是否有重复的函数实现或全局变量定义，考虑使用 inline 或移至 .cpp 文件", "medium"),
    (r"no matching function for call to", "函数调用参数类型不匹配", "检查函数签名，确认传入参数类型和数量正确", "medium"),
    (r"cannot convert.*to", "类型转换错误", "检查类型是否兼容，必要时使用显式类型转换", "medium"),
    (r"invalid conversion from", "无效的类型转换", "确认源类型和目标类型是否兼容", "medium"),
    (r"has no member named", "结构体或类中没有该成员", "检查成员名称拼写，确认使用正确的对象类型", "medium"),
    (r"Segmentation fault|segfault", "运行时内存访问错误", "检查指针是否已初始化，数组索引是否越界，是否存在空指针解引用", "high"),
    (r"CUDA (kernel )?launch failed", "CUDA kernel 启动失败", "检查网格/线程块维度是否合理，kernel 函数是否存在", "high"),
    (r"out of memory|OOM", "内存不足", "检查内存分配大小，确认是否存在内存泄漏", "high"),
    (r"CMake Error", "CMake 配置错误", "检查 CMakeLists.txt 语法，确认路径和依赖是否正确", "medium"),
    (r"No such file or directory", "找不到指定的文件或目录", "确认文件路径正确，检查文件是否已被移动或删除", "medium"),
    (r"permission denied", "文件权限不足", "检查文件和目录的读写权限", "medium"),
    (r"cudaError_t|cudaError|cudaGetErrorString", "CUDA API 调用错误", "检查 CUDA API 调用的参数和返回值，确认 GPU 可用", "high"),
    (r"redefinition of", "重复定义符号或类型", "检查是否有重复的类/结构体定义或函数声明与定义冲突", "medium"),
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class AnalyzeErrorInput:
    """Input schema for the analyze_error tool."""

    build_log: str


@dataclass
class ErrorEntry:
    """A single parsed error."""

    error_type: str = "unknown"
    severity: str = "error"
    file_path: str = ""
    line: int = 0
    column: int = 0
    message: str = ""


@dataclass
class AnalyzeErrorOutput:
    """Output schema for the analyze_error tool."""

    error_count: int = 0
    errors: List[Dict] = field(default_factory=list)
    summary: str = ""
    error: Optional[str] = None


@dataclass
class ErrorAnalysisEntry:
    """A single error with analysis and suggestions."""

    error_type: str = "unknown"
    severity: str = "error"
    file_path: str = ""
    line: int = 0
    column: int = 0
    message: str = ""
    possible_causes: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    risk_level: str = "medium"
    related_code: List[Dict] = field(default_factory=list)
    needs_more_context: bool = False


@dataclass
class ErrorAnalysisResult:
    """Complete error analysis output."""

    error_count: int = 0
    entries: List[ErrorAnalysisEntry] = field(default_factory=list)
    summary: str = ""
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_error(input_data: AnalyzeErrorInput) -> AnalyzeErrorOutput:
    """Parse a build error log and extract structured error information.

    Args:
        input_data: Raw build log text.

    Returns:
        AnalyzeErrorOutput with parsed errors and summary.
    """
    log_text = input_data.build_log.strip()
    logger.info(f"Tool: analyze_error log_size={len(log_text)}B")

    if not log_text:
        return AnalyzeErrorOutput(error="Empty build log")

    entries = _parse_errors(log_text)

    if not entries:
        return AnalyzeErrorOutput(
            error_count=0,
            summary="No recognized compiler errors found in the log.",
        )

    error_types = set(e.error_type for e in entries)
    files = set(e.file_path for e in entries if e.file_path)
    summary = (
        f"Found {len(entries)} error(s). "
        f"Types: {', '.join(sorted(error_types))}. "
        f"Files involved: {', '.join(sorted(files)) if files else 'unknown'}."
    )

    logger.info(f"analyze_error: {summary}")

    return AnalyzeErrorOutput(
        error_count=len(entries),
        errors=[_entry_to_dict(e) for e in entries],
        summary=summary,
    )


def analyze_with_context(
    build_log: str,
    retriever: Optional[object] = None,
) -> ErrorAnalysisResult:
    """Parse build errors and generate contextual analysis with suggestions.

    For each error with a file path, searches the indexed code to provide
    context-aware analysis and fix suggestions.

    Args:
        build_log: Raw build error log text.
        retriever: Optional Retriever for searching related code.

    Returns:
        ErrorAnalysisResult with detailed per-error analysis.
    """
    log_text = build_log.strip()
    logger.info(f"Tool: analyze_with_context log_size={len(log_text)}B")

    if not log_text:
        return ErrorAnalysisResult(error="Empty build log")

    entries = _parse_errors(log_text)
    if not entries:
        return ErrorAnalysisResult(
            error_count=0,
            summary="No recognized compiler errors found in the log.",
        )

    result_entries: List[ErrorAnalysisEntry] = []
    for e in entries:
        analysis = _analyze_single_error(e, retriever)
        result_entries.append(analysis)

    # Build overall summary
    error_types = set(a.error_type for a in result_entries)
    files = set(a.file_path for a in result_entries if a.file_path)
    risks = set(a.risk_level for a in result_entries)
    high_count = sum(1 for a in result_entries if a.risk_level == "high")
    need_context = sum(1 for a in result_entries if a.needs_more_context)

    summary = (
        f"Found {len(result_entries)} error(s). "
        f"Types: {', '.join(sorted(error_types))}. "
        f"Files: {', '.join(sorted(files)) if files else 'unknown'}. "
        f"Risk: {high_count} high, {len(risks)} levels. "
        f"{need_context} error(s) would benefit from reviewing more source context."
    )

    logger.info(f"analyze_with_context: {summary}")

    return ErrorAnalysisResult(
        error_count=len(result_entries),
        entries=result_entries,
        summary=summary,
    )


def format_analysis(result: ErrorAnalysisResult) -> str:
    """Format an ErrorAnalysisResult as a human-readable Markdown string."""
    if result.error:
        return f"Error: {result.error}"

    if result.error_count == 0:
        return f"## 编译错误分析\n\n{result.summary}"

    lines = [
        "## 编译错误分析",
        "",
        f"**摘要：** {result.summary}",
        "",
        "---",
        "",
    ]

    for i, entry in enumerate(result.entries, 1):
        lines.append(f"### 错误 {i}：{entry.file_path}:{entry.line}" if entry.file_path else f"### 错误 {i}")
        lines.append("")
        lines.append(f"| 项目 | 内容 |")
        lines.append(f"|------|------|")
        lines.append(f"| **错误类型** | {entry.error_type} |")
        lines.append(f"| **严重程度** | {entry.severity} |")
        lines.append(f"| **风险等级** | {entry.risk_level} |")
        if entry.file_path:
            lines.append(f"| **涉及文件** | `{entry.file_path}:{entry.line}` |")
        lines.append(f"| **错误信息** | {entry.message[:200]} |")
        lines.append("")

        if entry.possible_causes:
            lines.append(f"**可能原因：**")
            for cause in entry.possible_causes:
                lines.append(f"- {cause}")
            lines.append("")

        if entry.suggestions:
            lines.append(f"**建议修改方式：**")
            for sug in entry.suggestions:
                lines.append(f"- {sug}")
            lines.append("")

        if entry.related_code:
            lines.append(f"**相关源码：**")
            for rc in entry.related_code[:3]:
                lines.append(f"- `{rc.get('file_path', '?')}:{rc.get('start_line', 0)}` "
                           f"`{rc.get('symbol_name', '?')}` "
                           f"({rc.get('symbol_type', '?')})")
            lines.append("")

        if entry.needs_more_context:
            lines.append(f"**是否需要查看相关源码：** 是，建议查看上下文以获得更准确的分析。")
        else:
            lines.append(f"**是否需要查看相关源码：** 不需要，错误信息已足够定位问题。")

        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_errors(log_text: str) -> List[ErrorEntry]:
    """Parse raw log text into ErrorEntry list."""
    entries: List[ErrorEntry] = []

    for pattern, err_type in _ERROR_PATTERNS:
        for match in pattern.finditer(log_text):
            groups = match.groups()
            entry = ErrorEntry(error_type=err_type)

            if err_type == "compiler":
                entry.file_path = groups[0] or ""
                entry.line = int(groups[1]) if groups[1] else 0
                entry.column = int(groups[2]) if groups[2] else 0
                entry.severity = groups[4] or "error"
                entry.message = groups[5] or ""
            elif err_type == "linker":
                entry.message = match.group(0)
                if groups[0]:
                    entry.message = f"undefined reference to '{groups[0]}'"
            elif err_type == "cmake":
                entry.file_path = groups[0] or ""
                entry.line = int(groups[1]) if groups[1] else 0
                entry.message = groups[4] or match.group(0)
            elif err_type == "file":
                entry.message = match.group(0)
            elif err_type == "runtime":
                entry.message = match.group(0)

            if not any(e.message == entry.message and e.file_path == entry.file_path for e in entries):
                entries.append(entry)

    return entries


def _analyze_single_error(e: ErrorEntry, retriever=None) -> ErrorAnalysisEntry:
    """Analyze a single error with heuristics and optional code search."""
    causes, suggestions, risk = _match_cause_rules(e.message)

    entry = ErrorAnalysisEntry(
        error_type=e.error_type,
        severity=e.severity,
        file_path=e.file_path,
        line=e.line,
        column=e.column,
        message=e.message,
        possible_causes=causes,
        suggestions=suggestions,
        risk_level=risk,
    )

    # Search for related code
    if retriever and e.file_path:
        try:
            query = f"{e.file_path} {e.message[:100]}"
            results = retriever.search(query, top_k=3, file_path=e.file_path)
            entry.related_code = results
        except Exception as exc:
            logger.debug(f"Code search for error analysis failed: {exc}")

    # Determine if we need more context
    if not entry.related_code and e.file_path and risk != "low":
        entry.needs_more_context = True

    return entry


def _match_cause_rules(message: str) -> tuple:
    """Match error message against cause rules. Returns (causes, suggestions, risk)."""
    for pattern, cause, suggestion, risk in _CAUSE_RULES:
        if re.search(pattern, message, re.IGNORECASE):
            return (
                [cause],
                [suggestion],
                risk,
            )

    # Default fallback
    return (
        ["需要进一步分析错误信息以确定具体原因"],
        ["检查相关代码的语法和逻辑，确认依赖和包含路径正确"],
        "medium",
    )


def _entry_to_dict(e: ErrorEntry) -> Dict:
    """Convert ErrorEntry to dict (backward compatible)."""
    return {
        "error_type": e.error_type,
        "severity": e.severity,
        "file_path": e.file_path,
        "line": e.line,
        "column": e.column,
        "message": e.message,
    }
