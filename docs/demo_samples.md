# Demo Samples

All demos run against `examples/sample_cuda_project/` (9 files, 13 semantic chunks).

## 1. Index (`index`)

```bash
$ python -m src.main index examples/sample_cuda_project
```

**Output:**
```
Building index for: examples/sample_cuda_project
Scan complete: 9 files found
Step 1/4: Scanned 9 files
Chunking complete: 13 chunks (file:4, kernel:1, function:6, class:2)
Step 2/4: Created 13 chunks
Step 3/4: Generated 13 embeddings (dim=1536)
Step 4/4: Stored 13 chunks in vector store
Done. 13 chunks indexed. Index saved to data/indexes/index.json
```

---

## 2. Search (`search`)

```bash
$ python -m src.main search "CUDA FFT"
```

**Output:**
```
Query: CUDA FFT
Results: 5
============================================================

[1] README.md:1-11  __file__  (file)  score=0.027
    tags: [CUDA, UDP, semaphore, I2C, ONNX]

[2] src/shared_memory.cpp:1-99  __file__  (file)  score=0.022
    tags: [shared_memory, semaphore]

[3] src/fft_pipeline.cu:57-99  run_fft_pipeline  (function)  score=0.022
    tags: [CUDA, cuFFT]

[4] src/i2c_controller.cpp:1-70  __file__  (file)  score=0.014
    tags: [I2C]

[5] src/i2c_controller.hpp:14-43  I2CController  (class)  score=0.008
    tags: [I2C]
```

---

## 3. Q&A (`ask`)

```bash
$ python -m src.main ask "run_fft_pipeline函数做了什么？"
```

**Output (structured answer, all 5 sections):**

```markdown
## 结论
"run_fft_pipeline函数做了什么"相关的代码主要涉及以下符号：
__file__, SharedMemory, udp_recv_loop, main, apply_hann_window_kernel

## 相关源码位置
- README.md:1-11  (file)  score=0.032  [CUDA, UDP, semaphore, I2C, ONNX]
- src/shared_memory.h:17-58  SharedMemory  (class)  score=0.030
- src/udp_receiver.cpp:24-71  udp_recv_loop  (function)  score=0.026  [Socket, UDP, pthread]
- src/main.cu:21-49  main  (function)  score=0.024  [CUDA, UDP, I2C]
- src/fft_pipeline.cu:23-30  apply_hann_window_kernel  (kernel)  score=0.015  [CUDA, cuFFT]

## 分析过程
[retrieved code blocks shown with file:line references]

## 建议
- 使用 python src/main.py search "<关键词>" 进一步搜索相关代码
- 如需了解某个具体函数的完整实现，可查看对应源文件

## 不确定性
以上分析基于检索到的代码片段，未查看完整源文件。如需全面的分析，请直接查看完整源文件。
```

---

## 4. Document Generation (`doc --type module`)

```bash
$ python -m src.main doc "CUDA FFT Pipeline" --type module
```

**Output sections:**
- 模块职责 — technology tags, symbol count, file distribution
- 源码位置 — all 8 source files listed
- 核心流程 — 5-step pipeline description
- 关键函数 — table with function/type/file/line
- 输入输出 — parameter tables for each function
- 源实现 — full code blocks with citations
- 注意事项 — CUDA/pthread/semaphore/socket/I2C specific advice

---

## 5. Document Generation (`doc --type api`)

```bash
$ python -m src.main doc "SharedMemory" --type api
```

**Output sections:**
- 接口列表 — SharedMemory + I2CController classes, all functions with signatures
- 参数说明 — tables for each function parameter
- 返回值 — return types for all functions
- 使用示例 — auto-generated usage code snippet
- 源码位置 — file:line references with full code

---

## 6. Test Suggestion (`test-suggest`)

```bash
$ python -m src.main test-suggest "run_fft_pipeline"
```

**Output (6 sections):**

```markdown
# 测试建议 — run_fft_pipeline
源码位置: src/fft_pipeline.cu:57-99

## 函数签名
bool run_fft_pipeline(const float* data, int N) { ... }

## 正常路径测试
auto result = run_fft_pipeline(1.0f, 42);
// 验证：返回值有效，无异常抛出

## 边界条件测试
- data (const float*): 零值 0.0f, 负值 -1.0f, 极值 FLT_MAX/FLT_MIN, NaN/Inf
- N (int): 最小值 INT_MIN, 最大值 INT_MAX, 负值 -1, 零值 0
- 缓冲区大小不匹配测试

## 异常路径测试
- 空指针: data = nullptr
- 内存分配失败: 模拟内存不足
- cuFFT 失败: 模拟 plan 创建失败

## 并发与资源释放测试
- GPU 内存泄漏: cuda-memcheck
- 多 Stream 并发测试
- 资源生命周期: 初始化→使用→使用→清理
- 重复释放防护

## 测试框架建议 (Google Test)
class Run_fft_pipelineTest : public ::testing::Test {
    void SetUp() override { }
    void TearDown() override { }
};

TEST_F(Run_fft_pipelineTest, NormalCase) { ... }
TEST_F(Run_fft_pipelineTest, NullPointerSafety) { ... }
```

---

## 7. Build Error Analysis (`analyze-build`)

```bash
$ python -m src.main analyze-build --log "
src/fft_pipeline.cu:82:5: error: 'cufftPlan1d' was not declared in this scope
src/fft_pipeline.cu:82:30: error: expected ';' before 'plan'
undefined reference to 'cufftExecC2C'
"
```

**Output:**

```markdown
## 编译错误分析

摘要: Found 3 error(s). Types: compiler, linker.
Files: src/fft_pipeline.cu. Risk: 1 high, 3 levels.

### 错误 1: src/fft_pipeline.cu:82
| 错误类型  | compiler   |
| 严重程度  | error      |
| 风险等级  | medium     |
| 错误信息  | 'cufftPlan1d' was not declared in this scope |

可能原因:
- 未定义的标识符，可能缺少 #include 或拼写错误

建议修改方式:
- 检查是否包含了正确的头文件，确认函数/变量拼写正确

### 错误 2: src/fft_pipeline.cu:82
| 风险等级  | low        |
| 错误信息  | expected ';' before 'plan' |

可能原因:
- 缺少分号或逗号

### 错误 3
| 错误类型  | linker     |
| 风险等级  | high       |
| 错误信息  | undefined reference to 'cufftExecC2C' |

可能原因:
- 链接时找不到符号定义，可能缺少库链接或实现文件

建议修改方式:
- 检查 CMakeLists.txt 中是否链接了必要的库
```
