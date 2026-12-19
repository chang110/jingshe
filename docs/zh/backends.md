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
- `generate()` / `stream()`：**未实现**，抛 `ModelLoadError` 并提示改用 `backend=mock`。自回归生成（KV cache、采样、stop 序列）目前只在原生内核的 `native` 后端里实现（见下）。

依赖：`uv pip install -e ".[openvino]"`（装 `openvino>=2024.4`）。Intel NPU 还需要对应的 NPU 插件与驱动，`doctor` 会把"库缺失"和"设备缺失"分开报。

## mock 后端

[engine/mock.py](../../src/jingshe/engine/mock.py)。确定性输出，不需要任何设备，用于无 NPU 环境跑通服务、写测试、验证配置。

- `chat()` 取最后一条消息内容，输出 `[mock:<别名>] echo: <内容>`。
- `generate()` 按 `max_tokens` 截断字符数（近似，不是 token）。
- `stream()` 每 8 字符一片，用来验证 SSE 分片行为。

`max-context` 在 mock 里只记录不使用。

## 模型包要求

`native` 后端要求模型是一个 OpenVINO 导出目录，至少包含：

- `openvino_model.xml` + `openvino_model.bin`：stateful KV cache 的自回归 LLM IR，接口为 `input_ids` / `attention_mask` / `position_ids`（i64），可带第 4 个 `beam_idx`（i32）。
- `openvino_tokenizer.xml` + `.bin` 与 `openvino_detokenizer.xml` + `.bin`：tokenizer / detokenizer IR，在 CPU 上编译。tokenizer IR 用到 `openvino_tokenizers` 的扩展算子，`native.py` 会按 `OPENVINO_TOKENIZERS_PATH_GENAI` 约定登记扩展库。

Python `openvino` 后端接受 `core.compile_model` 能直接吃下的东西：OpenVINO IR 目录或 `.onnx`，但不支持生成。

对 decoder-only LLM，尚未实现：

1. chat template —— 目前 `chat()` 只是把消息按 `role: content` 拼接；`usage` 仍用空白分词近似，不是真实 token 计数。
2. 权重打包约定 —— 参考 basalt 的 `.basalt` pack 思路：把 IR、tokenizer、配置打成一个目录，避免用户手工拼路径。

## 新增一个后端

1. 在 `src/jingshe/engine/` 新建 `<vendor>.py`，实现 `Backend` 与 `LoadedModel`。
2. 在 [engine/registry.py](../../src/jingshe/engine/registry.py) 的 `_BACKENDS` 字典里注册名字。
3. 在 [config.py](../../src/jingshe/config.py) 的 `ModelConfig.backend` 枚举里加上这个名字（否则配置校验会拒绝）。
4. 需要原生加速时，在 `native/src/` 加对应实现并在 `native/CMakeLists.txt` 里用 option 开关，参考 `JINGSHE_WITH_OPENVINO` 的写法。
5. 在 `tests/` 加用例：至少覆盖 `available()` 的两种返回、`load()` 失败路径、以及 API 层的 404/503 映射。

## 原生内核现状

- `src/mock_backend.cpp`：mock 内核后端，CMake 默认构建。
- `src/openvino_backend.cpp`：OpenVINO 生成内核，只在 `-DJINGSHE_WITH_OPENVINO=ON` 且 `find_package(OpenVINO)` 成功时参与构建；否则 CMake 打印一行提示并跳过。
- `src/bindings.cpp`：pybind11 绑定；`-DJINGSHE_WITH_PYTHON=ON` 时产出扩展模块 `jingshe_kernel`（`native/build/py/Release/`），[engine/native.py](../../src/jingshe/engine/native.py) 的 `NativeBackend` 加载它。生成在释放 GIL 的 C++ 循环中执行，token 通过回调交回 Python 的队列，再由 `stream()` 产出。
- 生成循环：每个请求新建 `InferRequest` 持有独立 KV cache；首步喂入完整 prompt，之后每步喂入一个新 token 和它的绝对位置；温度 / top-p 采样与 stop 序列在 C++ 里处理。
- **NPU 路径**：不能直接编译动态 shape 的 `(?,?)` IR（`Upper bounds are not specified`）。内核检测到设备名含 `NPU` 时，按 `openvino.genai` 的做法设置 `NPU_USE_NPUW=YES`、`NPUW_LLM=YES`、`NPUW_LLM_BATCH_DIM`、`NPUW_LLM_SEQ_LEN_DIM`、`NPUW_LLM_MAX_PROMPT_LEN=1024`、`NPUW_LLM_MIN_RESPONSE_LEN=128`，其中 batch / seq 轴从 `ReadValue` 的 rank-4 初始状态形状推得（本机模型为 `[?,8,0,128]` → batch=0、seq=2）。NPUW 的 generate 阶段要求 `attention_mask` 覆盖全部已存 KV 加当前 token，所以 NPU 每步传累计长度的全 1 mask；CPU 仍只传当前步的 `seq_len` 个元素。
- 已知限制：每产出 1 个 token 是一次同步 `infer()`，本机 NPU 上约 6 秒 / token；采样按 token 解码后逐段做 stop 匹配；`finish_reason` 恒为 `"stop"`。
