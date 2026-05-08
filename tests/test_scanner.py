"""Tests for file_scanner.py"""

import tempfile
from pathlib import Path

import pytest

from src.parser.file_scanner import (
    scan_directory,
    _language_from_path,
    _should_ignore_dir,
    DEFAULT_MAX_SIZE_BYTES,
)


def _touch(path: Path, content: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class TestLanguageFromPath:
    def test_cpp_extensions(self):
        assert _language_from_path(Path("main.cpp")) == "c++"
        assert _language_from_path(Path("util.cc")) == "c++"
        assert _language_from_path(Path("util.cxx")) == "c++"
        assert _language_from_path(Path("core.c")) == "c"

    def test_cuda_extensions(self):
        assert _language_from_path(Path("kernel.cu")) == "cuda"
        assert _language_from_path(Path("helper.cuh")) == "cuda"

    def test_header_extensions(self):
        assert _language_from_path(Path("header.h")) == "c"
        assert _language_from_path(Path("header.hpp")) == "c++"

    def test_cmake_file(self):
        assert _language_from_path(Path("CMakeLists.txt")) == "cmake"

    def test_markdown_file(self):
        assert _language_from_path(Path("README.md")) == "markdown"

    def test_unknown_extension(self):
        assert _language_from_path(Path("image.png")) is None
        assert _language_from_path(Path("Makefile")) is None


class TestShouldIgnoreDir:
    def test_ignored_dirs(self):
        for d in [".git", "build", "__pycache__", ".vscode", ".idea", "node_modules", "dist"]:
            assert _should_ignore_dir(d), f"should ignore {d}"

    def test_not_ignored(self):
        for d in ["src", "include", "lib", "examples"]:
            assert not _should_ignore_dir(d), f"should not ignore {d}"


class TestScanDirectory:
    def test_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = scan_directory(tmp)
            assert results == []

    def test_scans_cpp_and_cuda_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "main.cpp", "int main() { return 0; }\n")
            _touch(root / "kernel.cu", "__global__ void foo() {}\n")
            _touch(root / "CMakeLists.txt", "cmake_minimum_required(VERSION 3.18)\n")
            _touch(root / "README.md", "# Project\n")
            _touch(root / "logo.png", "binary")

            results = scan_directory(str(root))
            assert len(results) == 4
            langs = {r["file_path"]: r["language"] for r in results}
            assert langs["main.cpp"] == "c++"
            assert langs["kernel.cu"] == "cuda"
            assert langs["CMakeLists.txt"] == "cmake"
            assert langs["README.md"] == "markdown"

    def test_ignores_hidden_and_build_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "src/main.cpp", "int main(){}")
            _touch(root / ".git/config", "dummy")
            _touch(root / "build/Makefile", "dummy")
            _touch(root / "__pycache__/main.cpython-310.pyc", "dummy")
            _touch(root / ".vscode/settings.json", "dummy")

            results = scan_directory(str(root))
            file_paths = [r["file_path"].replace("\\", "/") for r in results]
            assert "src/main.cpp" in file_paths
            assert len(results) == 1

    def test_includes_line_count_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            content = "line1\nline2\nline3"
            _touch(root / "test.cpp", content)

            results = scan_directory(str(root))
            assert len(results) == 1
            assert results[0]["line_count"] == 3
            assert results[0]["size_bytes"] > 0
            assert results[0]["content"] == content

    def test_skips_files_exceeding_max_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "small.cpp", "hello")
            big_content = "x" * 2000
            _touch(root / "big.cpp", big_content)

            results = scan_directory(str(root), max_file_size=100)
            file_paths = [r["file_path"] for r in results]
            assert "small.cpp" in file_paths
            assert "big.cpp" not in file_paths

    def test_file_path_is_relative(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "sub/dir/deep.cpp", "void f(){}")

            results = scan_directory(str(root))
            assert len(results) == 1
            assert results[0]["file_path"].replace("\\", "/") == "sub/dir/deep.cpp"

    def test_sample_project_scans_all_files(self):
        """Integration test against the real sample project."""
        import os
        sample = Path(__file__).parent.parent / "examples" / "sample_cuda_project"
        if not sample.is_dir():
            pytest.skip("sample project not found")

        results = scan_directory(str(sample))
        assert len(results) >= 8

        filenames = {r["file_path"].replace("\\", "/") for r in results}
        assert any("main.cu" in f for f in filenames)
        assert any("fft_pipeline.cu" in f for f in filenames)
        assert any("udp_receiver.cpp" in f for f in filenames)
        assert any("shared_memory.h" in f for f in filenames)
        assert any("shared_memory.cpp" in f for f in filenames)
        assert any("i2c_controller.hpp" in f for f in filenames)
        assert any("i2c_controller.cpp" in f for f in filenames)
        assert any("CMakeLists.txt" in f for f in filenames)

        # Verify each result has required fields
        for r in results:
            assert "file_path" in r
            assert "language" in r
            assert "size_bytes" in r
            assert "line_count" in r
            assert "content" in r
