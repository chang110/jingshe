# 开发

## 环境

要求 Python ≥ 3.11（本机验证于 3.14）。运行时依赖：`fastapi`、`uvicorn`、`pydantic`、`jinja2`；测试加 `pytest`、`httpx`；OpenVINO 是可选的 `openvino` extra。原生构建还使用 CMake ≥ 3.20、支持 C++20 的编译器、`pybind11` 与本机已安装的 OpenVINO Runtime SDK。

```powershell
uv venv .venv
uv pip install -e ".[dev]"                    # mock 与纯 Python 测试
uv pip install -e ".[dev,openvino]"           # 另装 Python OpenVINO（探测/编译）
```

包用 `src/` 布局；`pyproject.toml` 的 `[tool.pytest.ini_options]` 已设置 `pythonpath = ["src"]`，不安装也可跑测试。

## 测试

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pytest tests/test_basalt_features.py -q
```

当前套件收集 26 个用例，默认不需要 NPU：

| 文件 | 覆盖 |
| --- | --- |
| `tests/test_config.py` | 示例配置可加载、别名默认取模型目录名、snake/kebab 字段、未知字段拒绝 |
| `tests/test_engine.py` | mock 生成/流式、未知模型、重复别名、`health()` 不加载 |
| `tests/test_api.py` | 健康/模型列表、聊天非流式与 SSE、404、鉴权 |
| `tests/test_basalt_features.py` | 跨片段 stop、thinking 分流、工具调用解析、自定义模板、优先级与门控超时/满队/暂停/租约、采样参数/logprobs/usage/metrics、Anthropic 与 Completions、暂停/唤醒/休眠/加载/卸载生命周期、忙卸载拒绝 |
| `tests/test_kernel.py` | pybind11 mock 后端契约；可选真实设备回归（验证流式正文不包含 prompt 前缀）；扩展未构建或未设置环境变量时跳过 |

`fastapi.testclient` 在新版 `httpx` 下会有上游 `StarletteDeprecationWarning`，与项目代码无关。单元测试用 `backend: "mock"`，证明 HTTP/队列/解析/指标链路，不等于真实模型推理或采样数值已经验证。

真实设备回归默认跳过。已有可用的 OpenVINO IR 与 NPU 时，可显式运行它（会编译模型并生成两个贪心 token，耗时取决于设备）：

```powershell
$env:JINGSHE_REAL_NPU_MODEL = "models/Qwen3-1.7B-int8-ov"
.venv\Scripts\python.exe -m pytest tests/test_kernel.py -q
```

`JINGSHE_REAL_NPU_DEVICE` 可覆盖默认的 `NPU`。该用例只检查小型受控样本的流式前缀回归，不是采样数值等价性或性能基准。

## 原生内核

```powershell
# 只构建 C++ 测试库 / mock 内核
cmake -S native -B native/build
cmake --build native/build --config Release

# 完整 Python 扩展 + OpenVINO（路径按本机 .venv；需已安装 pybind11 与 OpenVINO SDK）
$py = (Resolve-Path .venv\Scripts\python.exe).Path
$site = (Resolve-Path .venv\Lib\site-packages).Path
cmake -S native -B native/build -DJINGSHE_WITH_OPENVINO=ON -DJINGSHE_WITH_PYTHON=ON `
  -DPython3_EXECUTABLE="$py" `
  -DOpenVINO_DIR="$site\openvino\cmake" `
  -Dpybind11_DIR="$site\pybind11\share\cmake\pybind11"
cmake --build native/build --config Release --parallel 8
```

- C++20。`JINGSHE_WITH_PYTHON=ON` 时 `pybind11_add_module` 产生 `jingshe_kernel*.pyd`（通常在 `native/build/py/Release/`，取决于生成器是否多配置）；否则静态库 `libjingshe_kernel.a` / `.lib`。
- 没找到 OpenVINO 或没开 `JINGSHE_WITH_OPENVINO` 时仅编译 mock 后端并打印 `OpenVINO kernel: disabled (...)`；这允许没有 NPU 的纯 Python 开发环境构建扩展。
- `engine/native.py` 会把仓库的 `native/build/py/Release` 加入导入路径；其它构建目录可通过 `PYTHONPATH` 或把 `.pyd` 放到可导入位置。
- 原生验证分三层：编译绑定并跑 `tests/test_kernel.py` 的 mock 契约；在真实设备上运行可选的流式回归及受控 HTTP/流式样本；对 basalt 采样数值做独立前向/对照。`cmake --build ... --config Release` 只证明可编译；自动化套件默认不加载真实 NPU IR，可选回归也只覆盖提示前缀剥离，没有把当前 C++ 采样链在真机逐 token 对照 basalt。做发布验证时应重新做真机冒烟并单独报告结果，不能从 pytest 通过外推。
- `native/build/` 与本地验证产物在 `.gitignore` 中；临时脚本/日志不要提交。

## 原生性能剖析

`scripts/profile_native.py` 直接使用 `NativeBackend` 和真实聊天模板，不创建 HTTP 服务，也不使用 mock 数字。显式选择设备、固定种子与请求参数，重复运行同一协议：

```powershell
.venv\Scripts\python.exe scripts\profile_native.py `
  --model models\Qwen3-1.7B-int8-ov --device NPU `
  --runs 3 --max-tokens 12 --temperature 0 --json > .tmp-run\profile.json
```

每次运行的 `stream.result.profile` 给出原生内核的 host wall-clock 分解（毫秒）：`lock_ms`（等同一模型推理锁）、`tokenize_ms`、`request_create_ms`、`baseline_detokenize_ms`、`input_prepare_ms`、`input_set_ms`、`prefill_infer_ms`（仅首次 `req.infer()`）、`decode_infer_ms`（其余 `req.infer()` 之和）、`output_ms`、`sample_ms`、`detokenize_ms`、`callback_ms` 与 `wall_ms`。`wall_ms` 从进入原生生成开始；脚本的 `outer_ms` 还包含 Python 流线程、队列交接及原生返回值的构建，`unaccounted_in_profile_ms = wall_ms - 各阶段之和` 是未归入阶段的残余开销（计时本身、循环控制、EOS/字符串检查等）。`prefill_ms`、`decode_ms`、`ttft_ms` 保持原有 API 口径：其中 `decode_ms` 包含首 token 之后的推理、采样、解码与回调，并非纯 NPU 时间。

这些数字不是硬件计数器、CPU 线程时间或算子级 profile，不能证明驱动内部如何执行。不同机器、编译缓存、提示长度、生成长度与并发都会改变结果；必须用相同模型、提示、参数和已预热进程比较改动，并保留原始输出。该脚本和 `tests/test_engine.py` 的契约用例不替代真实设备回归。

## `doctor` 排障

```powershell
.venv\Scripts\jingshe.exe -c jingshe_config.json doctor
```

每个配置后端输出一行 `[ok] backend …` 或 `[fail] …`，再为每个模型尝试加载并输出 `[ok] model …` / `[fail] model …`；配置缺失/非法退出码 2，任何检查失败退出码 1。示例占位配置的真实模型需先放到 `model` 路径；没有 NPU/OpenVINO 时用 `backend: "mock"` 可验证 HTTP 链路。

| 输出 | 原因与处理 |
| --- | --- |
| `jingshe_kernel module not built` | 原生扩展未构建；按上方完整命令构建，确认 `.pyd` 架构/Python ABI 与当前解释器一致 |
| `model 'x': load failed on NPU: …` / 缺 tokenizer IR | 模型目录缺 `openvino_model.xml` 或 tokenizer/detokenizer独立 IR；检查模型包，必要时先换 `CPU` |
| `model 'x': compile failed on NPU: Upper bounds are not specified` | 动态形状/插件未进入 NPUW LLM 路径；确认设备名含 `NPU`、安装匹配插件，必要时换 `CPU` |
| `openvino is not installed` / 缺 DLL | Python `openvino` 或原生 SDK/运行库未安装或不在路径；检查 `openvino` 的 `libs` 与 `openvino_tokenizers` |
| `model 'x': ... exceeding max context` | 请求提示 token 数超过 `max-context`；增大上限或缩短/模板化输入 |
| `doctor` 真的加载模型 | 会占用设备和内存，进程退出释放；只想查看服务状态而不加载权重时用 `GET /health` |

## 运行时调试

- 用 `backend: "mock"` 启动 `jingshe -c <config> serve`，curl `/health`、`/v1/models`、`/slots`、`/status`、`/metrics`，快速隔离 HTTP/配置问题。
- mock 的吞吐、tokenizer 和 logprob 是合成占位，不用来评价性能、模型输出质量或采样精度。
- 看门控行为：`/slots` 提供 active/queued、每槽 task id、等待队列、`admitted/timed_out/rejected_full`；`/metrics` 提供延迟直方图与错误计数。取消/排队/暂停竞争较难在单测覆盖，改 `runtime.py` 后应添加并发回归并重复运行。
- 原生线程异常经队列回到 Python；修改 C++ 返回结构时同步 `native/src/bindings.cpp`、`engine/native.py`、`engine/base.py` 和三处文档。

## 提交前

```powershell
.venv\Scripts\python.exe -m pytest -q
cmake --build native/build --config Release --parallel 8
git diff --check
git status --short
```

若改了真实硬件路径，另外记录构建配置、设备、模型、提示、参数、输出与基线，避免把未重测的旧结果写成当前结论。改 `engine/base.py` 或 `native/include/jingshe/backend.h` 契约时两侧同步，并更新中英文架构/后端/接口/配置和 README。
