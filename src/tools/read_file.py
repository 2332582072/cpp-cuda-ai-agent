"""Read file tool — reads source files with optional line range."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loguru import logger


@dataclass
class ReadFileInput:
    """Input schema for the read_file tool."""

    file_path: str
    start_line: Optional[int] = None
    end_line: Optional[int] = None


@dataclass
class ReadFileOutput:
    """Output schema for the read_file tool."""

    file_path: str
    content: str = ""
    total_lines: int = 0
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    error: Optional[str] = None


def read_file(project_root: str, input_data: ReadFileInput) -> ReadFileOutput:
    """Read a file (or line range) from the project directory.

    Args:
        project_root: Root directory that file paths are relative to.
        input_data: File path and optional line range.

    Returns:
        ReadFileOutput with file content.
    """
    root = Path(project_root).resolve()
    file_path = (root / input_data.file_path).resolve()

    # Security: ensure file is within project root
    try:
        file_path.relative_to(root)
    except ValueError:
        msg = f"Access denied: {input_data.file_path} is outside project root"
        logger.warning(msg)
        return ReadFileOutput(file_path=input_data.file_path, error=msg)

    if not file_path.exists():
        msg = f"File not found: {input_data.file_path}"
        logger.warning(msg)
        return ReadFileOutput(file_path=input_data.file_path, error=msg)

    if not file_path.is_file():
        msg = f"Not a file: {input_data.file_path}"
        logger.warning(msg)
        return ReadFileOutput(file_path=input_data.file_path, error=msg)

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()

        total = len(all_lines)
        start = (input_data.start_line or 1) - 1
        end = input_data.end_line or total

        # Clamp to valid range
        start = max(0, min(start, total - 1))
        end = max(start + 1, min(end, total))

        selected = all_lines[start:end]
        content = "".join(selected)

        logger.info(
            f"Tool: read_file {input_data.file_path} "
            f"lines {start + 1}-{end} (of {total})"
        )
        return ReadFileOutput(
            file_path=input_data.file_path,
            content=content,
            total_lines=total,
            start_line=start + 1,
            end_line=end,
        )
    except Exception as e:
        logger.error(f"read_file failed: {e}")
        return ReadFileOutput(file_path=input_data.file_path, error=str(e))
