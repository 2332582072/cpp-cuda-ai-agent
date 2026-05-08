"""Logging setup using loguru."""

import sys
from pathlib import Path

from loguru import logger


def setup_logger(log_dir: str = "data/logs", level: str = "INFO") -> None:
    """Configure loguru with console and file sinks.

    Args:
        log_dir: Directory for log files.
        level: Minimum log level for console output.
    """
    logger.remove()

    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    logger.add(
        log_path / "agent_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",
    )


__all__ = ["logger", "setup_logger"]
