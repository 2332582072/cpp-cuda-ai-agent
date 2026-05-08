"""Tests for chunker.py"""

import pytest

from src.parser.chunker import (
    chunk_files,
    _extract_symbols,
    _detect_tags,
    _find_matching_brace_end,
    _find_opening_brace_col,
)


class TestDetectTags:
    def test_cuda_tags(self):
        assert "CUDA" in _detect_tags("cudaMalloc(&ptr, size);")
        assert "CUDA" in _detect_tags("__global__ void kernel() {}")
        assert "CUDA" in _detect_tags("cudaDeviceSynchronize();")
        assert "cuFFT" in _detect_tags("cufftPlan1d(&plan, N, CUFFT_C2C, 1);")
        assert "cuFFT" in _detect_tags("cufftExecC2C(plan, d, d, CUFFT_FORWARD);")

    def test_socket_tags(self):
        assert "Socket" in _detect_tags("int sock = socket(AF_INET, SOCK_DGRAM, 0);")
        assert "UDP" in _detect_tags("recvfrom(sock, buf, sizeof(buf), 0")
        assert "UDP" in _detect_tags("SOCK_DGRAM")

    def test_pthread_tags(self):
        assert "pthread" in _detect_tags("pthread_mutex_lock(&mutex);")
        assert "pthread" in _detect_tags("PTHREAD_MUTEX_INITIALIZER")

    def test_shared_memory_tags(self):
        assert "shared_memory" in _detect_tags("shm_open(name, O_CREAT)")
        assert "shared_memory" in _detect_tags("mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED")

    def test_semaphore_tags(self):
        assert "semaphore" in _detect_tags("sem_wait(&sem);")
        assert "semaphore" in _detect_tags("sem_post(&sem);")

    def test_i2c_tags(self):
        assert "I2C" in _detect_tags("ioctl(fd, I2C_SLAVE, addr);")
        assert "I2C" in _detect_tags("linux/i2c-dev.h")

    def test_cmake_tags(self):
        assert "CMake" in _detect_tags("cmake_minimum_required(VERSION 3.18)")
        assert "CMake" in _detect_tags("add_executable(myapp main.cpp)")

    def test_no_false_positives(self):
        assert _detect_tags("int main() { return 0; }") == []


class TestBraceMatching:
    def test_simple_braces_same_line(self):
        lines = ["void foo() { return; }"]
        end = _find_matching_brace_end(lines, 0, 11)
        assert end == 0

    def test_braces_across_lines(self):
        lines = [
            "void foo() {",
            "    int x = 1;",
            "    if (x) {",
            "        x++;",
            "    }",
            "}",
        ]
        end = _find_matching_brace_end(lines, 0, 11)
        assert end == 5

    def test_nested_braces(self):
        lines = [
            "void bar() {",
            "    for (int i=0; i<10; i++) {",
            "        for (int j=0; j<10; j++) {",
            "            do_work(i, j);",
            "        }",
            "    }",
            "}",
        ]
        end = _find_matching_brace_end(lines, 0, 11)
        assert end == 6

    def test_braces_in_strings_ignored(self):
        lines = [
            'void baz() {',
            '    printf("hello { world }");',
            "    return;",
            "}",
        ]
        end = _find_matching_brace_end(lines, 0, 11)
        assert end == 3

    def test_braces_in_comments_ignored(self):
        lines = [
            "void qux() {",
            "    // this is { not } a brace",
            "    /* neither { is } this */ return;",
            "}",
        ]
        end = _find_matching_brace_end(lines, 0, 11)
        assert end == 3

    def test_opening_brace_col(self):
        assert _find_opening_brace_col("void foo() {", 0) == 11
        assert _find_opening_brace_col("void foo() {}", 0) == 11
        assert _find_opening_brace_col("no brace", 0) == -1


class TestExtractSymbols:
    def test_cpp_function(self):
        content = "int add(int a, int b) {\n    return a + b;\n}\n"
        chunks = _extract_symbols(content, "test.cpp", "c++")
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "add"
        assert chunks[0]["symbol_type"] == "function"
        assert chunks[0]["start_line"] == 1
        assert chunks[0]["end_line"] == 3
        assert "return a + b" in chunks[0]["content"]

    def test_cuda_kernel(self):
        content = "__global__ void myKernel(float* data, int N) {\n    int i = threadIdx.x;\n    data[i] = 0;\n}\n"
        chunks = _extract_symbols(content, "kernel.cu", "cuda")
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "myKernel"
        assert chunks[0]["symbol_type"] == "kernel"
        assert "CUDA" in chunks[0]["metadata"]["tags"]

    def test_cuda_device_function(self):
        content = "__device__ float helper(float x) {\n    return x * 2.0f;\n}\n"
        chunks = _extract_symbols(content, "helper.cu", "cuda")
        assert len(chunks) >= 1
        names = [c["symbol_name"] for c in chunks]
        assert "helper" in names

    def test_class_detection(self):
        content = (
            "class MyClass {\n"
            "public:\n"
            "    int getValue() { return m_val; }\n"
            "private:\n"
            "    int m_val;\n"
            "};\n"
        )
        chunks = _extract_symbols(content, "myclass.h", "c++")
        assert len(chunks) >= 1
        class_chunks = [c for c in chunks if c["symbol_type"] == "class"]
        assert len(class_chunks) == 1
        assert class_chunks[0]["symbol_name"] == "MyClass"

    def test_multiple_functions(self):
        content = (
            "void foo() {\n    bar();\n}\n"
            "\n"
            "int bar() {\n    return 1;\n}\n"
        )
        chunks = _extract_symbols(content, "multi.cpp", "c++")
        names = {c["symbol_name"] for c in chunks}
        assert "foo" in names
        assert "bar" in names

    def test_header_file_fallback(self):
        content = "#pragma once\n#define MAX_SIZE 1024\nextern int g_counter;\n"
        chunks = _extract_symbols(content, "config.h", "c")
        assert len(chunks) == 1
        assert chunks[0]["symbol_type"] == "file"
        assert chunks[0]["symbol_name"] == "__file__"

    def test_skips_forward_declarations(self):
        content = "void foo(int x);\nint bar();\n\nvoid foo(int x) {\n    return;\n}\n"
        chunks = _extract_symbols(content, "decl.cpp", "c++")
        assert len(chunks) == 1
        assert chunks[0]["symbol_name"] == "foo"


class TestChunkFiles:
    def test_chunks_have_required_fields(self):
        scanned = [
            {
                "file_path": "test.cpp",
                "language": "c++",
                "content": "int main() {\n    return 0;\n}\n",
                "size_bytes": 28,
                "line_count": 3,
            }
        ]
        chunks = chunk_files(scanned)
        assert len(chunks) == 1
        c = chunks[0]
        assert "id" in c
        assert c["file_path"] == "test.cpp"
        assert c["symbol_name"] in ("main", "__file__")
        assert c["symbol_type"] in ("function", "file")
        assert c["language"] == "c++"
        assert "start_line" in c
        assert "end_line" in c
        assert "content" in c
        assert "metadata" in c
        assert "tags" in c["metadata"]

    def test_chunks_have_unique_ids(self):
        scanned = [
            {
                "file_path": "a.cpp",
                "language": "c++",
                "content": "void fa() {\n}\nvoid fb() {\n}\n",
                "size_bytes": 30,
                "line_count": 3,
            }
        ]
        chunks = chunk_files(scanned)
        ids = [c["id"] for c in chunks]
        assert len(ids) == len(set(ids))


class TestSampleProject:
    def test_sample_project_chunks(self):
        """Integration test: chunk the sample project and verify key symbols."""
        from pathlib import Path
        from src.parser.file_scanner import scan_directory

        sample = Path(__file__).parent.parent / "examples" / "sample_cuda_project"
        if not sample.is_dir():
            pytest.skip("sample project not found")

        scanned = scan_directory(str(sample))
        chunks = chunk_files(scanned)

        assert len(chunks) >= 8

        names = {(c["symbol_name"], c["symbol_type"]) for c in chunks}
        # Expected symbols
        assert ("main", "function") in names
        assert ("run_fft_pipeline", "function") in names
        assert ("apply_hann_window_kernel", "kernel") in names
        assert ("udp_recv_loop", "function") in names
        assert ("SharedMemory", "class") in names
        assert ("I2CController", "class") in names

        # Check tags on key chunks
        fft_chunks = [c for c in chunks if c["symbol_name"] == "run_fft_pipeline"]
        assert len(fft_chunks) == 1
        tags = fft_chunks[0]["metadata"]["tags"]
        assert "CUDA" in tags or "cuFFT" in tags

        udp_chunks = [c for c in chunks if c["symbol_name"] == "udp_recv_loop"]
        assert len(udp_chunks) == 1
        assert "Socket" in udp_chunks[0]["metadata"]["tags"]
        assert "UDP" in udp_chunks[0]["metadata"]["tags"]
        assert "pthread" in udp_chunks[0]["metadata"]["tags"]
