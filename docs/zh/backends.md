# 后端

后端是"运行时适配层"：把 [engine/base.py](../../src/jingshe/engine/base.py) 的契约落到具体设备栈上。加一个 NPU 厂商 = 新增一个 `Backend` 实现，路由和配置结构都不用动。

## 契约

Python 侧（`engine/base.py`）：

```python
class Backend:
    name: str
    def available(self) -> tuple[bool, str]: ...   # (是否可用, 原因)；不加载权重
    def load(self, config: ModelConfig) -> LoadedModel: ...

class LoadedModel:
    def generate(self, prompt: str, params: GenerationParams) -> str: ...
    def stream(self, prompt: str, params: GenerationParams) -> Iterator[str]: ...
    def chat(self, messages: list[ChatMessage], params: GenerationParams) -> str: ...  # 有默认实现
    def close(self) -> None: ...                                                        # 默认空实现
```

C++ 侧 [native/include/jingshe/backend.h](../../native/include/jingshe/backend.h) 是同一份契约的镜像：`ModelSpec` / `GenerationParams` / `Model::generate(prompt, params, on_token)` / `Backend::available/load`。`Model::generate` 返回 `false` 表示回调要求中止。**改一侧要同步另一侧。**

约定：

- `available()` 必须便宜——`/health` 和 `doctor` 会调它，不能在这里加载权重。
- `load()` 的失败一律抛 `ModelLoadError`，消息里带上模型名和设备名，方便直接显示给用户。
- `stream()` 可以基于 `generate()` 实现（切片 yield），但真流式后端应自己分片。
- 已加载模型会被并发调用，`LoadedModel` 实现需自行保证线程安全。

## OpenVINO 后端

[engine/openvino.py](../../src/jingshe/engine/openvino.py)

- `available()`：导入 `openvino` → 建 `ov.Core()` → 列 `available_devices`。没装库返回 `(False, "openvino is not installed: ...")`，装了但没设备返回 `(False, "no OpenVINO device")`。
- `load()`：先查 `model` 路径存在（不存在抛 `path not found`），再 `core.compile_model(path, device, {"PRECISION": ...})`。`precision` 映射到 OpenVINO 的 `FP16` / `FP32` / `INT8` / `INT4`。底层异常统一包成 `ModelLoadError`，消息形如 `model 'x': compile failed on NPU: <原因>`。
- `generate()` / `stream()`：**未实现**，抛 `ModelLoadError` 并提示改用 `backend=mock`。原因是自回归生成需要 KV cache、采样器和 stop 序列处理，这部分要么在 Python 里写解码循环，要么下沉到原生内核（见下）。

依赖：`uv pip install -e ".[openvino]"`（装 `openvino>=2024.4`）。Intel NPU 还需要对应的 NPU 插件与驱动，`doctor` 会把"库缺失"和"设备缺失"分开报。

## mock 后端

[engine/mock.py](../../src/jingshe/engine/mock.py)。确定性输出，不需要任何设备，用于无 NPU 环境跑通服务、写测试、验证配置。

- `chat()` 取最后一条消息内容，输出 `[mock:<别名>] echo: <内容>`。
- `generate()` 按 `max_tokens` 截断字符数（近似，不是 token）。
- `stream()` 每 8 字符一片，用来验证 SSE 分片行为。

`max-context` 在 mock 里只记录不使用。

## 模型包要求

OpenVINO 后端目前接受 `core.compile_model` 能直接吃下的东西：OpenVINO IR 目录（含 `.xml` + `.bin`）或 `.onnx`。

对 decoder-only LLM，还需要（尚未实现）：

1. tokenizer 与 chat template —— 决定 `chat()` 怎么拼 prompt、`usage` 怎么算 token。
2. 解码循环 —— KV cache 管理、采样（temperature / top_p）、stop 序列匹配、`max_tokens` 截断并报 `finish_reason: "length"`。
3. 权重打包约定 —— 参考 basalt 的 `.basalt` pack 思路：把 IR、tokenizer、配置打成一个目录，避免用户手工拼路径。

## 新增一个后端

1. 在 `src/jingshe/engine/` 新建 `<vendor>.py`，实现 `Backend` 与 `LoadedModel`。
2. 在 [engine/registry.py](../../src/jingshe/engine/registry.py) 的 `_BACKENDS` 字典里注册名字。
3. 在 [config.py](../../src/jingshe/config.py) 的 `ModelConfig.backend` 枚举里加上这个名字（否则配置校验会拒绝）。
4. 需要原生加速时，在 `native/src/` 加对应实现并在 `native/CMakeLists.txt` 里用 option 开关，参考 `JINGSHE_WITH_OPENVINO` 的写法。
5. 在 `tests/` 加用例：至少覆盖 `available()` 的两种返回、`load()` 失败路径、以及 API 层的 404/503 映射。

## 原生内核现状

`native/` 目前是骨架：

- `src/mock_backend.cpp` 已实现，CMake 默认构建，产出静态库 `libjingshe_kernel.a`。
- `src/openvino_backend.cpp` 是草稿，**未编译验证**（本机没装 OpenVINO）。它按 `-DJINGSHE_WITH_OPENVINO=ON` 且 `find_package(OpenVINO)` 成功时才参与构建，关掉时 CMake 打印一行提示并跳过。
- Python 层与 C++ 层之间还没有绑定（无 pybind11 / ctypes 调用路径）。真正接上时要决定：谁持有 `CompiledModel` 的生命周期、错误怎么跨语言边界传、流式回调怎么映射到 Python 生成器。