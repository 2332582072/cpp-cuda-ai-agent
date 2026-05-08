"""Semantic code chunker for C++/CUDA source files.

Priority: function-level > class-level > file-level (fallback).
Tags are auto-detected from content keywords (CUDA, Socket, pthread, I2C, etc.).
"""

import hashlib
import re
from typing import Dict, List, Optional, Tuple

from loguru import logger

# ---------------------------------------------------------------------------
# Regex patterns for symbol detection
# ---------------------------------------------------------------------------

# CUDA kernel: __global__ void kernel_name(...)
_CUDA_KERNEL_RE = re.compile(
    r"__global__\s+[\w]+(?:<[^>]*>)?[\s*&]+\b(\w+)\s*\([^)]*\)",
    re.MULTILINE,
)

# CUDA device function: __device__ return_type name(...)
_CUDA_DEVICE_RE = re.compile(
    r"__device__\s+[\w]+(?:<[^>]*>)?[\s*&]+\b(\w+)\s*\([^)]*\)",
    re.MULTILINE,
)

# CUDA host function: __host__ return_type name(...)
_CUDA_HOST_RE = re.compile(
    r"__host__\s+[\w]+(?:<[^>]*>)?[\s*&]+\b(\w+)\s*\([^)]*\)",
    re.MULTILINE,
)

# Regular C/C++ function definition (outside class)
# Matches: return_type func_name ( args ) { ... }
# Handles qualifiers: virtual, static, inline, const, noexcept, override, final
_FUNCTION_RE = re.compile(
    r"(?:virtual\s+)?(?:static\s+)?(?:inline\s+)?(?:explicit\s+)?"
    r"[\w:]+(?:<[^>]*>)?[\s*&]+\b(\w+)\s*\([^)]*\)"
    r"\s*(?:const)?\s*(?:noexcept)?\s*(?:override)?\s*(?:final)?"
    r"\s*(?:\{|:)",
    re.MULTILINE,
)

# Class / struct declaration
_CLASS_RE = re.compile(
    r"(?:class|struct)\s+(\w+)\s*(?::\s*[^{;]+)?\s*\{",
    re.MULTILINE,
)

# CMake target: add_executable / add_library (not used directly, for reference)
_CMAKE_TARGET_RE = re.compile(
    r"(add_executable|add_library)\s*\(\s*(\w+)",
    re.MULTILINE,
)

# ---------------------------------------------------------------------------
# Tag detection keywords
# ---------------------------------------------------------------------------
# NOTE: patterns that end with an underscore or are prefixes (e.g. pthread_,
# CUFFT_) must NOT have a trailing \b, since they are followed by more word
# characters in practice (e.g. pthread_mutex_lock, CUFFT_C2C).

_TAG_PATTERNS: Dict[str, re.Pattern] = {
    "CUDA": re.compile(
        r"\b(cuda|cudaMalloc|cudaFree|cudaMemcpy|cudaMemset|cudaDeviceSynchronize"
        r"|cudaStream|cudaEvent|cudaGetErrorString|__global__|__device__|__host__"
        r"|cuda_runtime\.h|cuda\.h)\b",
        re.IGNORECASE,
    ),
    "cuFFT": re.compile(
        r"\b(cufft|cufftPlan|cufftExec|CUFFT_)", re.IGNORECASE
    ),
    "Socket": re.compile(
        r"\b(socket\(|AF_INET|SOCK_DGRAM|SOCK_STREAM|sockaddr_in|inet_ntoa"
        r"|recvfrom|sendto|bind\(|listen\(|accept\(|connect\()",
        re.IGNORECASE,
    ),
    "UDP": re.compile(
        r"\b(udp|SOCK_DGRAM|recvfrom|sendto|UDP)", re.IGNORECASE,
    ),
    "pthread": re.compile(
        r"\b(pthread_|PTHREAD_MUTEX|PTHREAD_COND|pthread_create|pthread_join"
        r"|pthread_detach)", re.IGNORECASE,
    ),
    "shared_memory": re.compile(
        r"\b(shm_open|shm_unlink|shmget|shmat|shmdt|mmap|munmap|MAP_SHARED"
        r"|ftruncate)", re.IGNORECASE,
    ),
    "semaphore": re.compile(
        r"\b(sem_open|sem_close|sem_wait|sem_post|sem_unlink|sem_trywait"
        r"|semaphore|SEM_FAILED)", re.IGNORECASE,
    ),
    "I2C": re.compile(
        r"\b(i2c|I2C|ioctl.*I2C|i2c-dev|I2C_SLAVE|linux/i2c)", re.IGNORECASE,
    ),
    "CMake": re.compile(
        r"\b(cmake_minimum_required|add_executable|add_library|target_link"
        r"|find_package|set\(CMAKE|include_directories)", re.IGNORECASE,
    ),
    "ONNX": re.compile(
        r"\b(onnx|ONNX|OrtCreateSession|OrtRun|OrtSession|onnxruntime)",
        re.IGNORECASE,
    ),
}


def _detect_tags(content: str) -> List[str]:
    """Detect engineering tags from source code content."""
    tags = []
    for tag, pattern in _TAG_PATTERNS.items():
        if pattern.search(content):
            tags.append(tag)
    return tags


# ---------------------------------------------------------------------------
# Symbol finder: uses regex + brace counting
# ---------------------------------------------------------------------------

def _find_matching_brace_end(
    lines: List[str], start_line_idx: int, brace_col: int
) -> Optional[int]:
    """Find the line index (0-based) of the matching closing brace.

    Skips braces inside strings, character literals, and comments.
    """
    depth = 0
    in_string = False
    in_char = False
    in_line_comment = False
    in_block_comment = False

    for i in range(start_line_idx, len(lines)):
        line = lines[i]
        col_start = brace_col if i == start_line_idx else 0

        j = col_start
        while j < len(line):
            ch = line[j]
            nxt = line[j + 1] if j + 1 < len(line) else ""

            if in_line_comment:
                pass
            elif in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    j += 2
                    continue
            elif in_string:
                if ch == "\\":
                    j += 2
                    continue
                elif ch == '"':
                    in_string = False
            elif in_char:
                if ch == "\\":
                    j += 2
                    continue
                elif ch == "'":
                    in_char = False
            elif ch == '"':
                in_string = True
            elif ch == "'":
                in_char = True
            elif ch == "/" and nxt == "/":
                in_line_comment = True
                j += 2
                continue
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                j += 2
                continue
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i

            j += 1

        in_line_comment = False

    return None


def _find_opening_brace_col(line: str, start_offset: int = 0) -> int:
    """Find the column of the opening brace on or after start_offset."""
    for i in range(start_offset, len(line)):
        if line[i] == "{":
            return i
    return -1


def _find_brace_in_content(
    content: str, start_pos: int
) -> Tuple[int, int]:
    """Search for the opening brace '{' at or after start_pos in content.

    Returns (brace_line_idx, brace_col) where both are 0-based.
    Returns (-1, -1) if no brace found.
    """
    # Find the '{' character
    brace_pos = content.find("{", start_pos)
    if brace_pos < 0:
        # Try the next line (brace on its own line)
        # Look for a '{' on a line after the declaration
        lines_after = content[start_pos:].split("\n")
        for offset, line in enumerate(lines_after):
            stripped = line.strip()
            if stripped == "{" or stripped.startswith("{"):
                # This is the opening brace
                brace_pos = start_pos + content[start_pos:].index("{")
                break
        else:
            return -1, -1

    if brace_pos < 0:
        return -1, -1

    brace_line_idx = content[:brace_pos].count("\n")
    prev_newline = content.rfind("\n", 0, brace_pos)
    brace_col = brace_pos - (prev_newline + 1) if prev_newline >= 0 else brace_pos
    return brace_line_idx, brace_col


def _extract_symbols(
    content: str, file_path: str, language: str
) -> List[Dict]:
    """Extract function/class/kernel symbols from a single file's content."""
    lines = content.split("\n")
    total_lines = len(lines)
    chunks: List[Dict] = []

    # Collect all candidate matches
    candidates: List[Tuple[str, re.Match]] = []

    for pattern, stype in [
        (_CUDA_KERNEL_RE, "kernel"),
        (_CUDA_DEVICE_RE, "device_function"),
        (_CUDA_HOST_RE, "host_function"),
        (_FUNCTION_RE, "function"),
        (_CLASS_RE, "class"),
    ]:
        for m in pattern.finditer(content):
            candidates.append((stype, m))

    # Sort by position in file
    candidates.sort(key=lambda x: x[1].start())

    # Track which line indices are already covered to avoid overlap
    covered_ranges: List[Tuple[int, int]] = []

    for stype, m in candidates:
        symbol_name = m.group(1) if m.lastindex and m.lastindex >= 1 else ""

        # Skip keyword-like names
        if symbol_name in (
            "if", "else", "for", "while", "switch", "return", "case",
            "do", "goto", "try", "catch", "throw", "sizeof", "typeof",
            "new", "delete", "const", "volatile", "static", "extern",
            "typedef", "using", "namespace",
        ):
            continue

        # Find opening brace — look in the match text first, then in the
        # content after the match end (for patterns that don't include `{`).
        match_text = m.group(0)
        brace_offset_in_match = match_text.find("{")

        if brace_offset_in_match >= 0:
            brace_pos = m.start() + brace_offset_in_match
        else:
            # Brace not in match — search in remainder of content
            brace_pos = content.find("{", m.end())
            if brace_pos < 0:
                continue

        brace_line_idx = content[:brace_pos].count("\n")
        prev_nl = content.rfind("\n", 0, brace_pos)
        brace_col = brace_pos - (prev_nl + 1) if prev_nl >= 0 else brace_pos

        # Get the start line (where the match begins)
        start_line_idx = content[: m.start()].count("\n")

        # Check overlap
        overlaps = any(
            brace_line_idx >= r[0] and brace_line_idx <= r[1]
            for r in covered_ranges
        )
        if overlaps:
            continue

        # Find matching close brace
        end_line_idx = _find_matching_brace_end(lines, brace_line_idx, brace_col)
        if end_line_idx is None:
            continue

        # Avoid tiny chunks
        if end_line_idx - start_line_idx < 1:
            continue

        chunk_lines = lines[start_line_idx : end_line_idx + 1]
        chunk_content = "\n".join(chunk_lines)

        tags = _detect_tags(chunk_content)

        chunk_id = hashlib.md5(
            f"{file_path}:{symbol_name}:{start_line_idx + 1}".encode()
        ).hexdigest()[:12]

        chunks.append({
            "id": chunk_id,
            "file_path": file_path,
            "symbol_name": symbol_name,
            "symbol_type": stype,
            "language": language,
            "start_line": start_line_idx + 1,
            "end_line": end_line_idx + 1,
            "content": chunk_content,
            "metadata": {
                "contains_cuda": "CUDA" in tags,
                "contains_socket": "Socket" in tags,
                "contains_pthread": "pthread" in tags,
                "contains_shared_memory": "shared_memory" in tags,
                "contains_i2c": "I2C" in tags,
                "tags": tags,
            },
        })

        covered_ranges.append((start_line_idx, end_line_idx))

    # Fallback: file-level chunk if no symbols found
    if not chunks:
        tags = _detect_tags(content)
        chunk_id = hashlib.md5(
            f"{file_path}:__file__:1".encode()
        ).hexdigest()[:12]
        chunks.append({
            "id": chunk_id,
            "file_path": file_path,
            "symbol_name": "__file__",
            "symbol_type": "file",
            "language": language,
            "start_line": 1,
            "end_line": total_lines,
            "content": content,
            "metadata": {
                "contains_cuda": "CUDA" in tags,
                "contains_socket": "Socket" in tags,
                "contains_pthread": "pthread" in tags,
                "contains_shared_memory": "shared_memory" in tags,
                "contains_i2c": "I2C" in tags,
                "tags": tags,
            },
        })

    return chunks


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def chunk_files(
    scanned_files: List[Dict],
) -> List[Dict]:
    """Chunk a list of scanned files into semantic code blocks.

    Args:
        scanned_files: List of dicts from file_scanner.scan_directory().
                       Each dict has file_path, language, content, etc.

    Returns:
        List of chunk dicts.
    """
    all_chunks: List[Dict] = []

    for f in scanned_files:
        file_path = f["file_path"]
        language = f["language"]
        content = f["content"]

        logger.debug(f"Chunking: {file_path}  lang={language}")
        chunks = _extract_symbols(content, file_path, language)
        all_chunks.extend(chunks)

    by_type: Dict[str, int] = {}
    for c in all_chunks:
        by_type[c["symbol_type"]] = by_type.get(c["symbol_type"], 0) + 1

    logger.info(
        f"Chunking complete: {len(all_chunks)} chunks from {len(scanned_files)} files "
        f"({by_type})"
    )
    return all_chunks
