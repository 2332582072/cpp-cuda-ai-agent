"""Generate doc tool — produces Markdown documentation from code chunks.

Supports multiple doc types: module, api, readme, debug.
All content is derived from retrieved code chunks — no fabrication.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from loguru import logger

# ---------------------------------------------------------------------------
# Regex helpers for extracting signatures from code
# ---------------------------------------------------------------------------

_FUNC_SIG_RE = re.compile(
    r"""(?:(?:virtual|static|inline|explicit|constexpr)\s+)*"""  # qualifiers
    r"""([\w:<>,\s*&]+?)\s+"""                                    # return type
    r"""(\w+)\s*"""                                                # name
    r"""\(([^)]*)\)""",                                            # params
    re.MULTILINE,
)

_CLASS_RE = re.compile(r"class\s+(\w+)\s*(?::\s*[^{]+)?\s*\{")

_MEMBER_RE = re.compile(r"^\s*(virtual\s+)?([\w:<>,\s*&]+)\s+(\w+)\s*(\([^)]*\))?", re.MULTILINE)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class GenerateDocInput:
    """Input schema for the generate_doc tool."""

    target: str
    related_code: List[Dict]
    doc_type: str = "module"  # module | api | readme | debug


@dataclass
class GenerateDocOutput:
    """Output schema for the generate_doc tool."""

    target: str
    doc_type: str = "module"
    markdown: str = ""
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_doc(input_data: GenerateDocInput) -> GenerateDocOutput:
    """Generate Markdown documentation for a module based on code chunks.

    Args:
        input_data: Target description, code chunks, and doc type.

    Returns:
        GenerateDocOutput with the generated Markdown document.
    """
    logger.info(
        f"Tool: generate_doc target='{input_data.target[:60]}' "
        f"type={input_data.doc_type} chunks={len(input_data.related_code)}"
    )

    if not input_data.related_code:
        return GenerateDocOutput(
            target=input_data.target,
            doc_type=input_data.doc_type,
            markdown=_no_code_template(input_data.target, input_data.doc_type),
        )

    chunks = input_data.related_code
    builders = {
        "module": _build_module_doc,
        "api": _build_api_doc,
        "readme": _build_readme_doc,
        "debug": _build_debug_doc,
    }

    builder = builders.get(input_data.doc_type, _build_module_doc)
    return GenerateDocOutput(
        target=input_data.target,
        doc_type=input_data.doc_type,
        markdown=builder(input_data.target, chunks),
    )


# ---------------------------------------------------------------------------
# Module documentation (default)
# Sections: 模块职责, 源码位置, 核心流程, 关键函数, 输入输出, 注意事项
# ---------------------------------------------------------------------------

def _build_module_doc(target: str, chunks: List[Dict]) -> str:
    """Build full module documentation."""
    files = sorted(set(c.get("file_path", "") for c in chunks))
    tags = _collect_tags(chunks)
    funcs = [c for c in chunks if c.get("symbol_type") in ("function", "kernel")]
    classes = [c for c in chunks if c.get("symbol_type") == "class"]
    files_only = [c for c in chunks if c.get("symbol_type") == "file"]

    lines = [
        f"# {target}",
        "",
        "## 模块职责",
        "",
        _derive_responsibility(target, chunks, tags),
        "",
    ]

    # 源码位置
    lines.append("## 源码位置")
    lines.append("")
    for f in files:
        lines.append(f"- `{f}`")
    lines.append("")

    # 核心流程
    lines.append("## 核心流程")
    lines.append("")
    lines.append(_derive_flow(target, funcs, classes))
    lines.append("")

    # 关键函数
    if funcs or classes:
        lines.append("## 关键函数")
        lines.append("")
        lines.append("| 符号 | 类型 | 文件 | 行号 |")
        lines.append("|------|------|------|------|")
        for c in funcs + classes:
            name = c.get("symbol_name", "?")
            stype = c.get("symbol_type", "?")
            fpath = c.get("file_path", "?")
            sl = c.get("start_line", 0)
            el = c.get("end_line", 0)
            lines.append(f"| `{name}` | {stype} | `{fpath}` | {sl}-{el} |")
        lines.append("")

    # 输入输出
    lines.append("## 输入输出")
    lines.append("")
    lines.append(_derive_io(target, funcs, classes))
    lines.append("")

    # 核心实现 (code blocks)
    lines.append("## 核心实现")
    lines.append("")
    for c in chunks:
        lines.extend(_render_code_block(c))
    lines.append("")

    # 注意事项
    lines.append("## 注意事项")
    lines.append("")
    lines.extend(_derive_notes(tags))
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# API documentation
# Sections: 接口列表, 参数说明, 返回值, 使用示例, 源码位置
# ---------------------------------------------------------------------------

def _build_api_doc(target: str, chunks: List[Dict]) -> str:
    """Build API/interface documentation."""
    funcs = [c for c in chunks if c.get("symbol_type") in ("function", "kernel")]
    classes = [c for c in chunks if c.get("symbol_type") == "class"]
    tags = _collect_tags(chunks)

    lines = [
        f"# API 接口说明 — {target}",
        "",
        "## 接口列表",
        "",
    ]

    # List all interfaces
    if classes:
        for c in classes:
            name = c.get("symbol_name", "?")
            fpath = c.get("file_path", "?")
            lines.append(f"- **class `{name}`** — `{fpath}`")
        lines.append("")

    if funcs:
        for c in funcs:
            name = c.get("symbol_name", "?")
            fpath = c.get("file_path", "?")
            sl = c.get("start_line", 0)
            sig = _extract_signature(c.get("content", ""))
            lines.append(f"- **`{name}`** — `{fpath}:{sl}`")
            if sig:
                lines.append(f"  - 签名：`{sig}`")
        lines.append("")

    # 参数说明
    lines.append("## 参数说明")
    lines.append("")
    for c in funcs + classes:
        name = c.get("symbol_name", "?")
        content = c.get("content", "")
        params = _extract_params(content)
        if params:
            lines.append(f"### {name}")
            lines.append("")
            lines.append("| 参数 | 类型 | 说明 |")
            lines.append("|------|------|------|")
            for p_name, p_type in params:
                lines.append(f"| `{p_name}` | `{p_type}` | — |")
            lines.append("")
    if not any(_extract_params(c.get("content", "")) for c in funcs + classes):
        lines.append("未能从代码中自动提取参数信息。请参考下方源码实现。")
        lines.append("")

    # 返回值
    lines.append("## 返回值")
    lines.append("")
    for c in funcs:
        name = c.get("symbol_name", "?")
        content = c.get("content", "")
        ret = _extract_return(content)
        if ret:
            lines.append(f"- **{name}**：返回 `{ret}`")
    lines.append("")

    # 使用示例
    lines.append("## 使用示例")
    lines.append("")
    lines.append("```cpp")
    lines.append(_derive_usage_example(funcs, classes))
    lines.append("```")
    lines.append("")

    # 源码位置
    lines.append("## 源码位置")
    lines.append("")
    for c in chunks:
        fpath = c.get("file_path", "?")
        sl = c.get("start_line", 0)
        el = c.get("end_line", 0)
        name = c.get("symbol_name", "?")
        lines.append(f"- `{fpath}:{sl}-{el}` — `{name}`")
    lines.append("")

    # Core code blocks
    lines.append("## 源码参考")
    lines.append("")
    for c in chunks:
        lines.extend(_render_code_block(c))
    lines.append("")

    lines.append("## 注意事项")
    lines.append("")
    lines.append("- 本文档由 AI Coding Agent 自动生成，基于检索到的代码片段。")
    lines.append("- API 签名从源码中自动提取，可能与实际声明有差异。")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# README documentation
# Sections: 概述, 快速开始, 依赖, 核心模块, 构建说明
# ---------------------------------------------------------------------------

def _build_readme_doc(target: str, chunks: List[Dict]) -> str:
    """Build README fragment."""
    tags = _collect_tags(chunks)
    files = sorted(set(c.get("file_path", "") for c in chunks))
    funcs = [c for c in chunks if c.get("symbol_type") in ("function", "kernel")]
    classes = [c for c in chunks if c.get("symbol_type") == "class"]

    cmake_chunks = [c for c in chunks if c.get("language") == "cmake"]

    lines = [
        f"# {target}",
        "",
        "## 概述",
        "",
        _derive_responsibility(target, chunks, tags),
        "",
    ]

    # 技术标签
    if tags:
        lines.append("**技术栈：** " + ", ".join(f"`{t}`" for t in sorted(tags)))
        lines.append("")

    # 快速开始
    lines.append("## 快速开始")
    lines.append("")
    lines.append("```bash")
    lines.append("# 构建项目")
    lines.append("mkdir build && cd build")
    lines.append("cmake ..")
    lines.append("make -j$(nproc)")
    lines.append("```")
    lines.append("")

    # 依赖
    lines.append("## 依赖")
    lines.append("")
    if cmake_chunks:
        deps = _extract_cmake_deps(cmake_chunks)
        for dep in deps:
            lines.append(f"- {dep}")
    else:
        for tag in sorted(tags):
            lines.append(f"- {tag}")
    lines.append("")

    # 核心模块
    lines.append("## 核心模块")
    lines.append("")
    lines.append("| 模块/符号 | 类型 | 文件 |")
    lines.append("|-----------|------|------|")
    for c in funcs + classes:
        name = c.get("symbol_name", "?")
        stype = c.get("symbol_type", "?")
        fpath = c.get("file_path", "?")
        lines.append(f"| `{name}` | {stype} | `{fpath}` |")
    lines.append("")

    # 构建说明
    lines.append("## 构建说明")
    lines.append("")
    lines.append("- 需要 CMake 3.18+")
    if "cuda" in [c.get("language", "") for c in chunks]:
        lines.append("- 需要 CUDA Toolkit")
    if "CUDA" in tags or "cuFFT" in tags:
        lines.append("- 需要 cuFFT 库")
    lines.append("- 使用 `cmake --build build` 编译")
    lines.append("")

    # 源码文件列表
    lines.append("## 文件结构")
    lines.append("")
    for f in files:
        lines.append(f"- `{f}`")
    lines.append("")

    lines.append("---")
    lines.append("*本文档由 AI Coding Agent 自动生成。*")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Debug documentation
# Sections: 常见问题, 调试方法, 关键断点位置, 日志输出
# ---------------------------------------------------------------------------

def _build_debug_doc(target: str, chunks: List[Dict]) -> str:
    """Build debugging guide."""
    funcs = [c for c in chunks if c.get("symbol_type") in ("function", "kernel")]
    tags = _collect_tags(chunks)

    lines = [
        f"# 调试说明 — {target}",
        "",
        "## 常见问题",
        "",
    ]

    # Derive common issues from tags and content
    if "CUDA" in tags:
        lines.append("- **CUDA kernel 启动失败**：检查线程块/网格维度，确认 GPU 内存分配成功")
        lines.append("- **cuFFT 执行失败**：检查 plan 是否正确创建，输入数据是否对齐")
    if "pthread" in tags:
        lines.append("- **线程死锁**：检查 mutex 的 lock/unlock 配对，避免嵌套锁")
        lines.append("- **数据竞争**：确认共享数据的访问都在锁保护范围内")
    if "shared_memory" in tags or "semaphore" in tags:
        lines.append("- **共享内存访问错误**：检查 shm_open/mmap 返回值，确认权限正确")
        lines.append("- **信号量死锁**：确认 sem_wait/sem_post 调用配对正确")
    if "Socket" in tags or "UDP" in tags:
        lines.append("- **UDP 数据丢失**：检查 recvfrom 缓冲区大小，处理 EINTR")
        lines.append("- **端口绑定失败**：确认端口未被占用，检查 bind() 返回值")
    if "I2C" in tags:
        lines.append("- **I2C 通信超时**：检查设备地址和总线路径，确认设备已连接")
    lines.append("")

    # 调试方法
    lines.append("## 调试方法")
    lines.append("")
    lines.append("### 通用方法")
    lines.append("")
    lines.append("- 使用 `gdb` / `cuda-gdb` 进行断点调试")
    lines.append("- 在关键路径添加日志输出确认执行流")
    lines.append("- 使用 `cuda-memcheck` 检查 CUDA 内存错误")
    lines.append("- 使用 `valgrind` / `helgrind` 检查内存泄漏和线程问题")
    lines.append("")

    # 关键断点位置
    lines.append("## 关键断点位置")
    lines.append("")
    lines.append("| 符号 | 文件 | 行号 | 调试目的 |")
    lines.append("|------|------|------|----------|")
    for c in funcs[:10]:
        name = c.get("symbol_name", "?")
        fpath = c.get("file_path", "?")
        sl = c.get("start_line", 0)
        purpose = _debug_purpose(name, c.get("content", ""))
        lines.append(f"| `{name}` | `{fpath}` | {sl} | {purpose} |")
    lines.append("")

    # 日志
    lines.append("## 日志输出")
    lines.append("")
    lines.append("建议在以下位置添加调试日志：")
    lines.append("")
    for c in funcs:
        name = c.get("symbol_name", "?")
        fpath = c.get("file_path", "?")
        sl = c.get("start_line", 0)
        if name != "__file__":
            lines.append(f"- `{fpath}:{sl}` — 函数 `{name}` 入口和出口")
    lines.append("")
    lines.append("建议日志格式：")
    lines.append('```cpp')
    lines.append('std::cerr << "[DEBUG] function_name: key_var = " << value << std::endl;')
    lines.append('```')
    lines.append("")

    # 源码位置
    lines.append("## 源码位置")
    lines.append("")
    for c in chunks:
        fpath = c.get("file_path", "?")
        sl = c.get("start_line", 0)
        el = c.get("end_line", 0)
        name = c.get("symbol_name", "?")
        lines.append(f"- `{fpath}:{sl}-{el}` — `{name}`")
    lines.append("")

    lines.append("---")
    lines.append("*本文档由 AI Coding Agent 自动生成。*")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helper: content analysis
# ---------------------------------------------------------------------------

def _collect_tags(chunks: List[Dict]) -> set:
    """Collect all tags from chunks."""
    tags = set()
    for c in chunks:
        for t in c.get("metadata", {}).get("tags", []):
            tags.add(t)
    return tags


def _extract_signature(content: str) -> str:
    """Extract the first function/class signature from content."""
    match = _FUNC_SIG_RE.search(content)
    if match:
        ret_type, name, params = match.groups()
        return f"{ret_type.strip()} {name}({params})"
    class_match = _CLASS_RE.search(content)
    if class_match:
        return f"class {class_match.group(1)}"
    return ""


def _extract_params(content: str) -> List[tuple]:
    """Extract parameter names and types from a function signature."""
    match = _FUNC_SIG_RE.search(content)
    if not match:
        return []
    params_str = match.group(3)
    if not params_str or params_str.strip() in ("", "void"):
        return []
    params = []
    for p in params_str.split(","):
        p = p.strip()
        if not p:
            continue
        parts = p.rsplit(None, 1)
        if len(parts) == 2:
            params.append((parts[1], parts[0]))  # (name, type)
        else:
            params.append((parts[0], "?"))
    return params


def _extract_return(content: str) -> Optional[str]:
    """Extract return type from function content."""
    match = _FUNC_SIG_RE.search(content)
    if match:
        return match.group(1).strip()
    return None


def _derive_responsibility(target: str, chunks: List[Dict], tags: set) -> str:
    """Derive module responsibility description from chunks and tags."""
    funcs = [c for c in chunks if c.get("symbol_type") in ("function", "kernel")]
    classes = [c for c in chunks if c.get("symbol_type") == "class"]
    names = [c.get("symbol_name", "?") for c in funcs + classes if c.get("symbol_name") != "__file__"]

    parts = [f"**{target}** 模块"]

    if tags:
        parts.append(f"涉及 {', '.join(sorted(tags))} 等技术。")

    if names:
        parts.append(f"核心符号包括：{'、'.join(f'`{n}`' for n in names[:8])}。")

    parts.append(f"该模块包含 {len(chunks)} 个代码块，分布在 {len(set(c.get('file_path', '') for c in chunks))} 个源文件中。")

    return "".join(parts)


def _derive_flow(target: str, funcs: List[Dict], classes: List[Dict]) -> str:
    """Derive a high-level flow description."""
    names = [c.get("symbol_name", "?") for c in funcs if c.get("symbol_name") != "__file__"]

    if not names:
        return "未能从检索结果中推导核心流程。请参考下方源码。\n"

    lines = ["该模块的核心处理流程如下：", ""]
    for i, name in enumerate(names[:8], 1):
        c = funcs[i - 1] if i - 1 < len(funcs) else None
        fpath = c.get("file_path", "") if c else ""
        sl = c.get("start_line", 0) if c else 0
        lines.append(f"{i}. **{name}** — `{fpath}:{sl}`")

    return "\n".join(lines)


def _derive_io(target: str, funcs: List[Dict], classes: List[Dict]) -> str:
    """Derive input/output description."""
    lines = []
    for c in funcs:
        name = c.get("symbol_name", "?")
        if name == "__file__":
            continue
        params = _extract_params(c.get("content", ""))
        ret = _extract_return(c.get("content", ""))
        if params or ret:
            lines.append(f"**{name}**：")
            if params:
                pdesc = ", ".join(f"`{p[0]}: {p[1]}`" for p in params)
                lines.append(f"  - 输入：{pdesc}")
            if ret:
                lines.append(f"  - 输出：`{ret}`")

    if not lines:
        lines.append("未能自动提取输入输出信息。请参考源码实现。")

    return "\n".join(lines)


def _derive_notes(tags: set) -> List[str]:
    """Derive module-specific notes from tags."""
    notes = []

    if "CUDA" in tags:
        notes.append("- CUDA kernel 调用需要检查 `cudaGetLastError()` 返回值。")
        notes.append("- 注意 GPU 内存分配与释放的配对（`cudaMalloc` / `cudaFree`）。")
    if "cuFFT" in tags:
        notes.append("- cuFFT plan 使用后需要调用 `cufftDestroy(plan)` 释放资源。")
    if "pthread" in tags:
        notes.append("- 注意 `pthread_mutex_lock` / `pthread_mutex_unlock` 的配对使用。")
        notes.append("- 避免在持有锁的情况下进行耗时操作。")
    if "shared_memory" in tags:
        notes.append("- 共享内存使用后需要调用 `shm_unlink` 清理。")
    if "semaphore" in tags:
        notes.append("- 信号量使用后需要调用 `sem_close` 和 `sem_unlink`。")
    if "Socket" in tags or "UDP" in tags:
        notes.append("- Socket 使用后需要调用 `close()` 释放资源。")
        notes.append("- 注意处理 `EINTR` 错误码。")
    if "I2C" in tags:
        notes.append("- I2C 通信前需要确认设备地址和总线路径。")

    notes.append("- 本文档由 AI Coding Agent 自动生成，基于检索到的代码片段。")
    notes.append("- 可能未覆盖模块的全部实现细节，建议结合完整源文件阅读。")
    notes.append("- 如发现遗漏或错误，可重新索引代码库后再次生成。")

    return notes


def _derive_usage_example(funcs: List[Dict], classes: List[Dict]) -> str:
    """Generate a usage example snippet."""
    lines = ["// 使用示例（自动生成）", ""]

    # Instantiate classes
    for c in classes:
        name = c.get("symbol_name", "?")
        if name != "__file__":
            lines.append(f"{name} instance(/* args */);")

    if classes:
        lines.append("")

    # Call functions
    for c in funcs:
        name = c.get("symbol_name", "?")
        params = _extract_params(c.get("content", ""))
        if name != "__file__":
            if params:
                args = ", ".join(f"/* {p[0]}: {p[1]} */" for p in params)
                lines.append(f"auto result = {name}({args});")
            else:
                lines.append(f"{name}();")

    if len(lines) <= 2:
        lines.append("// 请参考源码获取具体用法")

    return "\n".join(lines)


def _debug_purpose(name: str, content: str) -> str:
    """Derive the debugging purpose of a function."""
    if "init" in name.lower():
        return "初始化入口"
    elif "cleanup" in name.lower() or "stop" in name.lower():
        return "资源释放"
    elif "kernel" in name.lower() or "__global__" in content:
        return "CUDA kernel 入口"
    elif "recv" in name.lower() or "read" in name.lower():
        return "数据接收"
    elif "write" in name.lower() or "send" in name.lower():
        return "数据发送"
    elif "main" in name.lower():
        return "程序入口"
    else:
        return "核心逻辑"


def _extract_cmake_deps(cmake_chunks: List[Dict]) -> List[str]:
    """Extract dependencies from CMake chunks."""
    deps = set()
    for c in cmake_chunks:
        content = c.get("content", "")
        for m in re.finditer(r"find_package\s*\(\s*(\w+)", content):
            deps.add(m.group(1))
        for m in re.finditer(r"target_link_libraries\s*\([^)]+\)", content):
            libs = m.group(0)
            for lib in re.findall(r"\b(\w+)\b", libs):
                if lib.lower() not in ("target_link_libraries", "public", "private", "interface"):
                    deps.add(lib)
    return sorted(deps) if deps else ["CMake", "C++17"]


def _render_code_block(c: Dict) -> List[str]:
    """Render a code block for the doc."""
    name = c.get("symbol_name", "?")
    fpath = c.get("file_path", "?")
    sl = c.get("start_line", 0)
    el = c.get("end_line", 0)
    lang = c.get("language", "cpp")
    content = c.get("content", "")
    tags = c.get("metadata", {}).get("tags", [])

    lines = [f"### {name}"]
    lines.append("")
    lines.append(f"- **位置：** `{fpath}:{sl}-{el}`")
    lines.append(f"- **类型：** {c.get('symbol_type', '?')}")
    if tags:
        lines.append(f"- **标签：** {', '.join(f'`{t}`' for t in tags)}")
    lines.append("")
    lines.append(f"```{lang}")
    lines.append(content)
    lines.append("```")
    lines.append("")
    return lines


def _no_code_template(target: str, doc_type: str = "module") -> str:
    """Template when no code chunks are available."""
    type_names = {
        "module": "模块说明",
        "api": "API 接口说明",
        "readme": "README",
        "debug": "调试说明",
    }
    type_name = type_names.get(doc_type, "文档")

    return f"""\
# {type_name} — {target}

## 未找到相关代码

未能在已索引的代码库中找到与「{target}」相关的代码块。

建议：
- 确认项目目录已通过 `python src/main.py index <dir>` 建立索引
- 使用 `python src/main.py search "<关键词>"` 搜索相关代码
- 检查目标模块名称是否与代码中的命名一致

---

*本文档由 AI Coding Agent 自动生成。*
"""
