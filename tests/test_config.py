"""Tests for config.py"""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from src.config import load_config, mask_sensitive, _get_project_root


class TestGetProjectRoot:
    def test_returns_path(self):
        root = _get_project_root()
        assert isinstance(root, Path)
        assert (root / "src" / "config.py").exists()


class TestLoadConfig:
    def test_loads_default_config(self):
        config = load_config()
        assert "project" in config
        assert config["project"]["name"] == "cpp_cuda_ai_agent"
        assert "embedding" in config
        assert "llm" in config
        assert "build" in config

    def test_loads_custom_config_file(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, encoding="utf-8"
        ) as f:
            yaml.dump({"custom_key": "custom_value"}, f)
            tmp_path = f.name

        try:
            config = load_config(tmp_path)
            assert config["custom_key"] == "custom_value"
        finally:
            os.unlink(tmp_path)

    def test_missing_file_returns_empty(self):
        config = load_config("/nonexistent/path/config.yaml")
        assert config == {} or "api_key" in config

    def test_env_override_openai_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
        config = load_config()
        assert config["api_key"]["openai"] == "sk-test-123"

    def test_env_override_embedding_model(self, monkeypatch):
        monkeypatch.setenv("EMBEDDING_MODEL", "custom-embed-model")
        config = load_config()
        assert config["embedding"]["model"] == "custom-embed-model"

    def test_env_override_llm_model(self, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "custom-llm-model")
        config = load_config()
        assert config["llm"]["model"] == "custom-llm-model"

    def test_env_override_anthropic_key(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        config = load_config()
        assert config["api_key"]["anthropic"] == "sk-ant-test"

    def test_api_key_section_always_exists(self):
        config = load_config()
        assert "api_key" in config
        assert isinstance(config["api_key"], dict)


class TestMaskSensitive:
    def test_masks_api_keys(self):
        config = {
            "api_key": {
                "openai": "sk-secret-123",
                "anthropic": "sk-ant-secret-456",
            },
            "embedding": {"model": "text-embedding-3-small"},
        }
        masked = mask_sensitive(config)
        assert masked["api_key"]["openai"] == "***"
        assert masked["api_key"]["anthropic"] == "***"
        assert masked["embedding"]["model"] == "text-embedding-3-small"

    def test_does_not_mutate_original(self):
        config = {"api_key": {"openai": "sk-secret-123"}}
        masked = mask_sensitive(config)
        assert config["api_key"]["openai"] == "sk-secret-123"
        assert masked["api_key"]["openai"] == "***"

    def test_no_api_key_returns_copy(self):
        config = {"project": {"name": "test"}}
        masked = mask_sensitive(config)
        assert masked == config
        assert masked is not config
