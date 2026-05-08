"""Recursive file scanner for C++/CUDA project directories."""

from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

# File extensions we care about
_SOURCE_EXTENSIONS: Dict[str, str] = {
    ".c": "c",
    ".cpp": "c++",
    ".cc": "c++",
    ".cxx": "c++",
    ".cu": "cuda",
    ".h": "c",
    ".hpp": "c++",
    ".cuh": "cuda",
}

_SPECIAL_FILES: Dict[str, str] = {
    "CMakeLists.txt": "cmake",
    "README.md": "markdown",
}

_TEXT_EXTENSIONS = {".md", ".txt"}

# Directories to skip
_IGNORED_DIRS: set = {
    ".git",
    "build",
    "cmake-build-debug",
    "cmake-build-release",
    "__pycache__",
    ".vscode",
    ".idea",
    "node_modules",
    "dist",
    ".venv",
    "venv",
    "cmake-build-*",
}

# File size limit (5 MB)
DEFAULT_MAX_SIZE_BYTES = 5 * 1024 * 1024


def _language_from_path(file_path: Path) -> Optional[str]:
    """Determine the language tag for a source file."""
    name = file_path.name
    if name in _SPECIAL_FILES:
        return _SPECIAL_FILES[name]
    suffix = file_path.suffix.lower()
    if suffix in _SOURCE_EXTENSIONS:
        return _SOURCE_EXTENSIONS[suffix]
    if suffix in _TEXT_EXTENSIONS:
        return "text"
    return None


def _should_ignore_dir(dir_name: str) -> bool:
    """Check if a directory should be skipped."""
    return dir_name in _IGNORED_DIRS or dir_name.endswith(("-build",))


def scan_directory(
    root_dir: str,
    max_file_size: int = DEFAULT_MAX_SIZE_BYTES,
) -> List[Dict]:
    """Recursively scan a C++/CUDA project directory for source files.

    Args:
        root_dir: Path to the project root.
        max_file_size: Maximum file size in bytes. Larger files are skipped.

    Returns:
        List of dicts with keys: file_path, language, size_bytes, line_count, content.
    """
    root = Path(root_dir).resolve()
    if not root.is_dir():
        logger.error(f"Not a directory: {root}")
        return []

    results: List[Dict] = []

    for entry in root.rglob("*"):
        # Skip ignored directories
        if any(_should_ignore_dir(p.name) for p in entry.parents):
            continue
        if entry.is_dir():
            if _should_ignore_dir(entry.name):
                continue
            # Skip empty dirs
            continue

        if not entry.is_file():
            continue

        language = _language_from_path(entry)
        if language is None:
            continue

        # Check file size before reading
        try:
            size_bytes = entry.stat().st_size
        except OSError as e:
            logger.warning(f"Failed to stat {entry}: {e}")
            continue

        if size_bytes > max_file_size:
            logger.warning(f"Skipping {entry} ({size_bytes} bytes exceeds max {max_file_size})")
            continue

        # Read content
        try:
            content = entry.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            logger.warning(f"Failed to read {entry}: {e}")
            continue

        line_count = content.count("\n") + (1 if content else 0)

        rel_path = str(entry.relative_to(root))

        logger.debug(f"Scanned: {rel_path}  lang={language}  lines={line_count}  size={size_bytes}")

        results.append({
            "file_path": rel_path,
            "language": language,
            "size_bytes": size_bytes,
            "line_count": line_count,
            "content": content,
        })

    logger.info(f"Scan complete: {len(results)} files found in {root}")
    return results
