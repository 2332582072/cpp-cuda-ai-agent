"""Configuration loader — YAML file + environment variable overrides."""

import os
from pathlib import Path
from typing import Any, Dict

import yaml


def _get_project_root() -> Path:
    return Path(__file__).parent.parent


def load_config(config_path: str | None = None) -> Dict[str, Any]:
    """Load configuration from YAML, with env-var overrides for secrets.

    Args:
        config_path: Path to config file. Defaults to config/default.yaml.

    Returns:
        Configuration dictionary.
    """
    root = _get_project_root()

    if config_path is None:
        config_path = root / "config" / "default.yaml"
    else:
        config_path = Path(config_path)

    config: Dict[str, Any] = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

    # --- environment variable overrides ---
    config.setdefault("api_key", {})

    if val := os.environ.get("OPENAI_API_KEY"):
        config["api_key"]["openai"] = val
    if val := os.environ.get("ANTHROPIC_API_KEY"):
        config["api_key"]["anthropic"] = val
    if val := os.environ.get("EMBEDDING_MODEL"):
        config.setdefault("embedding", {})
        config["embedding"]["model"] = val
    if val := os.environ.get("LLM_MODEL"):
        config.setdefault("llm", {})
        config["llm"]["model"] = val

    return config


def mask_sensitive(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy with sensitive fields masked for display."""
    import copy

    safe = copy.deepcopy(config)
    if "api_key" in safe:
        for k in safe["api_key"]:
            safe["api_key"][k] = "***"
    return safe


# Backward-compatible alias
_mask_sensitive = mask_sensitive
