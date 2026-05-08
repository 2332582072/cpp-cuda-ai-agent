"""Test suggestion tool — analyzes functions and generates test case suggestions.

Based on function signatures, code content, and engineering tags, generates:
- Normal case tests
- Boundary condition tests
- Error/exception path tests
- Concurrency / resource lifecycle tests
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from loguru import logger


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TestSuggestInput:
    """Input schema for the test_suggest tool."""

    function_name: str
    related_code: List[Dict] = field(default_factory=list)


@dataclass
class TestSuggestOutput:
    """Output schema for the test_suggest tool."""

    function_name: str
    markdown: str = ""
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_test_suggestions(input_data: TestSuggestInput) -> TestSuggestOutput:
    """Generate test case suggestions for a function.

    Args:
        input_data: Function name and related code chunks from search.

    Returns:
        TestSuggestOutput with Markdown formatted test suggestions.
    """
    fn_name = input_data.function_name.strip()
    logger.info(f"Tool: test_suggest function='{fn_name}' chunks={len(input_data.related_code)}")

    if not fn_name:
        return TestSuggestOutput(function_name=fn_name, error="Empty function name")

    # Find the best-matching chunk for this function
    target = _find_target_chunk(fn_name, input_data.related_code)

    if not target:
        return TestSuggestOutput(
            function_name=fn_name,
            markdown=_not_found_template(fn_name),
        )

    content = target.get("content", "")
    tags = target.get("metadata", {}).get("tags", [])
    fpath = target.get("file_path", "?")
    sl = target.get("start_line", 0)
    el = target.get("end_line", 0)

    # Analyze the function
    sig = _extract_function_info(content)
    params = sig["params"]
    ret_type = sig["return_type"]
    is_void = ret_type == "void"

    # Generate test sections
    lines = [
        f"# 测试建议 — `{fn_name}`",
        "",
        f"**源码位置：** `{fpath}:{sl}-{el}`",
        "",
        "## 函数签名",
        "",
        f"```cpp",
        f"{content[:200]}",
        f"```",
        "",
    ]

    # Normal cases
    lines.append("## 正常路径测试")
    lines.append("")
    lines.extend(_normal_case_tests(fn_name, params, ret_type, is_void, content))
    lines.append("")

    # Boundary conditions
    lines.append("## 边界条件测试")
    lines.append("")
    lines.extend(_boundary_tests(fn_name, params, content, tags))
    lines.append("")

    # Error paths
    lines.append("## 异常路径测试")
    lines.append("")
    lines.extend(_error_path_tests(fn_name, params, content, tags))
    lines.append("")

    # Concurrency / resource
    if _has_concurrency_concern(content, tags):
        lines.append("## 并发与资源释放测试")
        lines.append("")
        lines.extend(_concurrency_tests(fn_name, content, tags))
        lines.append("")

    # Test skeleton
    lines.append("## 测试框架建议")
    lines.append("")
    lines.extend(_test_framework(fn_name, params, ret_type, content))
    lines.append("")

    # Disclaimer
    lines.append("---")
    lines.append("*以上测试建议由 AI Coding Agent 自动生成，不会自动修改任何源文件。*")
    lines.append("*请根据实际项目需求调整测试用例。*")
    lines.append("")

    return TestSuggestOutput(
        function_name=fn_name,
        markdown="\n".join(lines),
    )


# ---------------------------------------------------------------------------
# Function analysis
# ---------------------------------------------------------------------------

_FUNC_PARSE_RE = re.compile(
    r"""(?:(?:virtual|static|inline|explicit|constexpr|__global__|__device__|__host__)\s+)*"""
    r"""([\w:<>,\s*&]+?)\s+"""       # return type
    r"""(\w+)\s*"""                   # name
    r"""\(([^)]*)\)""",               # params
    re.MULTILINE,
)


def _find_target_chunk(name: str, chunks: List[Dict]) -> Optional[Dict]:
    """Find the chunk that best matches the function name."""
    # Exact match
    for c in chunks:
        if c.get("symbol_name") == name:
            return c
    # Case-insensitive match
    name_lower = name.lower()
    for c in chunks:
        if c.get("symbol_name", "").lower() == name_lower:
            return c
    # Substring match
    for c in chunks:
        if name_lower in c.get("symbol_name", "").lower():
            return c
    # Just return first chunk if available
    return chunks[0] if chunks else None


def _extract_function_info(content: str) -> Dict:
    """Extract function signature info from source code."""
    match = _FUNC_PARSE_RE.search(content)
    if not match:
        return {"return_type": "?", "name": "?", "params": []}

    ret_type = match.group(1).strip()
    params_str = match.group(3)

    params = []
    if params_str and params_str.strip() not in ("", "void"):
        for p in params_str.split(","):
            p = p.strip()
            if not p:
                continue
            parts = p.rsplit(None, 1)
            if len(parts) == 2 and _is_param_name(parts[1]):
                params.append({"name": parts[1], "type": parts[0]})
            else:
                params.append({"name": p, "type": "?"})

    return {"return_type": ret_type, "name": match.group(2), "params": params}


def _is_param_name(token: str) -> bool:
    """Check if a token looks like a parameter name."""
    return not any(kw in token for kw in ("const", "*", "&", "<", ">", "::"))


def _has_concurrency_concern(content: str, tags: List[str]) -> bool:
    """Check if function has concurrency or resource lifecycle concerns."""
    indicators = [
        "pthread", "mutex", "lock", "unlock",
        "sem_wait", "sem_post", "sem_",
        "shm_open", "mmap", "munmap",
        "cudaMalloc", "cudaFree", "cudaMemcpy",
        "socket", "bind", "recv", "send",
        "malloc", "free", "new", "delete",
        "open", "close",
    ]
    content_lower = content.lower()
    for ind in indicators:
        if ind.lower() in content_lower:
            return True
    concurrency_tags = {"pthread", "shared_memory", "semaphore", "Socket", "UDP", "CUDA"}
    return bool(set(tags) & concurrency_tags)


# ---------------------------------------------------------------------------
# Test case generation
# ---------------------------------------------------------------------------

def _normal_case_tests(name: str, params: List[Dict], ret_type: str, is_void: bool, content: str) -> List[str]:
    """Generate normal path test cases."""
    lines = []

    # Build a sample call
    args = []
    for p in params:
        args.append(_sample_value(p["type"], p["name"]))

    call = f"{name}({', '.join(args)})"
    if is_void:
        lines.append(f"```cpp")
        lines.append(f"// 基本功能验证")
        lines.append(f"{call};")
        lines.append(f"// 验证：无异常抛出，预期行为正确")
        lines.append(f"```")
    else:
        lines.append(f"```cpp")
        lines.append(f"// 基本功能验证")
        lines.append(f"auto result = {call};")
        lines.append(f"// 验证：返回值有效，无异常抛出")
        lines.append(f"```")

    lines.append("")
    lines.append(f"- 验证函数 `{name}` 在正常输入下能够正确执行")
    if params:
        lines.append(f"- 使用典型、有效的参数值进行测试")

    return lines


def _boundary_tests(name: str, params: List[Dict], content: str, tags: List[str]) -> List[str]:
    """Generate boundary condition tests."""
    lines = []

    for p in params:
        ptype = p["type"]
        pname = p["name"]

        if "int" in ptype and "*" not in ptype and "&" not in ptype:
            lines.append(f"- **{pname}（{ptype}）边界测试：**")
            lines.append(f"  - 最小值：`{pname} = 0` 或 `{pname} = INT_MIN`")
            lines.append(f"  - 最大值：`{pname} = INT_MAX`")
            lines.append(f"  - 负值：`{pname} = -1`")
        elif "size_t" in ptype.lower() or "unsigned" in ptype.lower():
            lines.append(f"- **{pname}（{ptype}）边界测试：**")
            lines.append(f"  - 零值：`{pname} = 0`")
            lines.append(f"  - 最大值：`{pname} = SIZE_MAX`")
        elif "float" in ptype or "double" in ptype:
            lines.append(f"- **{pname}（{ptype}）边界测试：**")
            lines.append(f"  - 零值：`{pname} = 0.0f`")
            lines.append(f"  - 负值：`{pname} = -1.0f`")
            lines.append(f"  - 极值：`{pname} = FLT_MAX / FLT_MIN`")
            lines.append(f"  - NaN/Inf：`{pname} = NAN` / `{pname} = INFINITY`")
        elif "*" in ptype:
            lines.append(f"- **{pname}（指针 {ptype}）边界测试：**")
            lines.append(f"  - 空指针：`{pname} = nullptr`")
            lines.append(f"  - 已释放内存：使用悬空指针（use-after-free）")

    if not params:
        lines.append("- 函数无参数，边界测试主要关注外部状态（如全局变量、文件系统状态等）")

    # Array/size pairs
    size_params = [p for p in params if "size" in p["name"].lower() or "count" in p["name"].lower() or "N" == p["name"] or "len" in p["name"].lower()]
    ptr_params = [p for p in params if "*" in p["type"]]
    if size_params and ptr_params:
        lines.append(f"- **缓冲区大小不匹配：** 传入的 size/count 参数与实际缓冲区大小不一致")

    return lines


def _error_path_tests(name: str, params: List[Dict], content: str, tags: List[str]) -> List[str]:
    """Generate error path test cases."""
    lines = []

    # Null pointer checks
    ptr_params = [p for p in params if "*" in p["type"]]
    if ptr_params:
        for p in ptr_params:
            lines.append(f"- **空指针异常：** 传入 `{p['name']} = nullptr`，验证函数是否正确处理（返回错误码或断言）")

    # Resource allocation failure simulation
    if "cudaMalloc" in content or "malloc" in content or "new" in content:
        lines.append("- **内存分配失败：** 模拟内存不足场景，验证错误处理路径")
    if "cufft" in content.lower():
        lines.append("- **cuFFT 失败：** 模拟 cuFFT plan 创建失败，验证错误传播")
    if "socket" in content.lower() or "bind" in content.lower() or "recv" in content.lower():
        lines.append("- **网络错误：** 模拟 socket/bind 失败，验证错误处理和资源清理")
    if "shm_open" in content.lower() or "mmap" in content.lower():
        lines.append("- **共享内存失败：** 模拟 shm_open/mmap 失败，验证回退逻辑")
    if "open" in content.lower() or "read" in content.lower() or "write" in content.lower():
        lines.append("- **I/O 错误：** 模拟文件打开/读写失败，验证错误返回")

    if not lines:
        lines.append("- **参数验证：** 传入无效参数组合，验证函数是否有适当的错误处理")
        lines.append("- **状态异常：** 在模块未正确初始化的情况下调用函数")

    return lines


def _concurrency_tests(name: str, content: str, tags: List[str]) -> List[str]:
    """Generate concurrency and resource lifecycle tests."""
    lines = []

    if "pthread" in content.lower() or "mutex" in content.lower() or "lock" in content.lower():
        lines.append("- **多线程并发访问：** 同时从多个线程调用函数，验证数据一致性")
        lines.append("- **死锁测试：** 验证锁的获取顺序是否一致，避免死锁")
        lines.append("- **锁的生命周期：** 验证异常路径下锁是否被正确释放")

    if "sem_" in content.lower():
        lines.append("- **信号量竞态：** 多个进程/线程同时操作信号量，验证同步正确性")
        lines.append("- **信号量泄漏：** 验证异常退出时信号量是否被正确关闭和释放")

    if "shm_open" in content.lower() or "mmap" in content.lower() or "munmap" in content.lower():
        lines.append("- **资源泄漏：** 验证所有路径下共享内存和文件描述符都被正确释放")
        lines.append("- **重复初始化：** 多次调用初始化函数，验证幂等性或报错行为")

    if "cudaMalloc" in content.lower() or "cudaFree" in content.lower():
        lines.append("- **GPU 内存泄漏：** 使用 `cuda-memcheck` 验证无内存泄漏")
        lines.append("- **多 Stream 并发：** 验证 CUDA kernel 在多 stream 下的正确性")

    if "socket" in content.lower():
        lines.append("- **Socket 泄漏：** 验证异常路径下 socket 被正确关闭")
        lines.append("- **端口占用：** 验证端口已被占用时的错误处理")

    lines.append("- **资源生命周期：** 按 初始化→使用→使用→清理 顺序测试")
    lines.append("- **重复释放：** 验证 double-free 场景是否有防护")

    return lines


def _test_framework(name: str, params: List[Dict], ret_type: str, content: str) -> List[str]:
    """Generate test framework code skeleton."""
    lines = [
        "建议使用 Google Test 或 Catch2 框架：",
        "",
        "```cpp",
        "#include <gtest/gtest.h>",
        "",
        f"class {name.capitalize()}Test : public ::testing::Test {{",
        "protected:",
        "    void SetUp() override {",
        "        // 初始化测试环境",
        "    }",
        "    void TearDown() override {",
        "        // 清理测试环境",
        "    }",
        "};",
        "",
    ]

    # Normal case test
    args = []
    arg_refs = []
    for p in params:
        val = _sample_value(p["type"], p["name"])
        args.append(f"{p['type']} {p['name']} = {val}")
        arg_refs.append(p["name"])

    call = f"{name}({', '.join(arg_refs)})"

    lines.append(f"TEST_F({name.capitalize()}Test, NormalCase) {{")
    for a in args:
        lines.append(f"    {a};")
    if ret_type != "void" and ret_type != "?":
        lines.append(f"    auto result = {call};")
        if "bool" in ret_type:
            lines.append(f"    EXPECT_TRUE(result);")
        elif "int" in ret_type:
            lines.append(f"    EXPECT_GE(result, 0);")
        else:
            lines.append(f"    EXPECT_NE(result, nullptr);")
    else:
        lines.append(f"    EXPECT_NO_THROW({call});")
    lines.append(f"}}")
    lines.append("")

    # Null test for pointer params
    ptr_params = [p for p in params if "*" in p["type"]]
    if ptr_params:
        lines.append(f"TEST_F({name.capitalize()}Test, NullPointerSafety) {{")
        for p in ptr_params:
            lines.append(f"    {p['type']} {p['name']} = nullptr;")
        lines.append(f"    // 函数应安全处理空指针（返回错误码或不崩溃）")
        lines.append(f"}}")
        lines.append("")

    lines.append("```")
    return lines


def _sample_value(ptype: str, pname: str) -> str:
    """Generate a sample value for a parameter type."""
    ptype_lower = ptype.lower().replace("const ", "").strip()
    if "int" in ptype_lower and "size_t" not in ptype_lower:
        return "42"
    elif "size_t" in ptype_lower or "unsigned" in ptype_lower:
        return "1024"
    elif "float" in ptype_lower:
        return "1.0f"
    elif "double" in ptype_lower:
        return "1.0"
    elif "bool" in ptype_lower:
        return "true"
    elif "char*" in ptype_lower or "const char*" in ptype_lower:
        return f'"/test/{pname}"'
    elif "*" in ptype_lower:
        return "nullptr"
    elif "string" in ptype_lower:
        return f'"{pname}_test"'
    else:
        return "/* value */"


def _not_found_template(fn_name: str) -> str:
    """Template when the function is not found."""
    return f"""\
# 测试建议 — `{fn_name}`

## 未找到函数

未能在已索引的代码库中找到函数 `{fn_name}`。

建议：
- 确认项目目录已通过 `python src/main.py index <dir>` 建立索引
- 使用 `python src/main.py search "{fn_name}"` 搜索相关代码
- 检查函数名拼写是否正确

---

*以上测试建议由 AI Coding Agent 自动生成。*
"""
