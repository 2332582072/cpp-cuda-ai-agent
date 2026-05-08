"""C++/CUDA AI Coding Agent — entry point."""

import sys
from pathlib import Path

# Add project root to sys.path so `src.*` imports work when running this file directly.
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.cli import build_parser
from src.config import load_config
from src.utils.logger import setup_logger


def main():
    config = load_config()
    log_cfg = config.get("logging", {})
    log_dir = config.get("paths", {}).get("logs_dir", "data/logs")

    setup_logger(
        log_dir=log_dir,
        level=log_cfg.get("level", "INFO"),
    )

    parser = build_parser()
    args = parser.parse_args()

    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
