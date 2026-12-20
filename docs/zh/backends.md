# 后端

后端把 [engine/base.py](../../src/jingshe/engine/base.py) 中的契约绑定到具体运行时。新增 NPU 厂商通常新增一个 `Backend` 实现和注册项，HTTP 路由与配置结构不变。

## 契约

```python
class Backend:
    name: str
    def available(self) -> tuple[bool, str]: ...   # (是否可用, 原因)，不加载权重
    def load(self, config: ModelConfig) -> LoadedModel: ...

class LoadedModel:
    tokenizer_capable = False
    def generate(self, prompt: str, params: GenerationParams) -> str: ...
    def stream(self, prompt: str, params: GenerationParams) -> Iterator[str]: ...
    def stream_detailed(self, prompt: str, params: GenerationParams) -> GenerationStream: ...
    def tokenize(self, text: str) -> list[int]: ...
    def detokenize(self, ids: list[int]) -> str: ...
    def chat(self, messages, params) -> str: ...   # 默认实现
    def close(self) -> None: ...                    # 默认空实现
```

`GenerationStream` 迭代 `TokenEvent(text, id, logprob, top_logprobs)`；迭代完成后 `stream.result` 是 `GenerationResult`。文本 `stream()` 与详细流共用同一条原生路径，前者丢弃空文本并只产出片段。只有 `tokenizer_capable=True` 的后端暴露真实 tokenizer。

C++ 侧 [backend.h](../../native/include/jingshe/backend.h) 是对应契约：`ModelSpec`、`GenerationParams`、`TokenEvent`、`GenerationResult`、`Model::generate` / `generate_detailed` / `tokenize` / `detokenize` / `close`、`Backend::available` / `load`。`generate_detailed` 的回调返回 `false` 表示取消；返回的 `GenerationResult` 记录 `ok`、`cancelled`、`finish_reason`、错误、token 数、prefill/decode/TTFT 毫秒。基类默认详细实现适配只有旧文本 `generate()` 的后端；原生 OpenVINO 覆写它。

约定：

- `available()` 必须轻量，不加载模型；`/health` 与 `doctor` 会调用。
- `load()` 失败抛 `ModelLoadError`（C++ 返回空指针和错误文本），包含模型名和设备名。
- 一个已加载模型被多请求共享；实现须保证线程安全并隔离请求级状态（如 KV）。
- `close()` 应释放设备资源；已关闭模型不再被使用。Python `openvino` 的 `close` 只丢掉引用，native 的 `close` 目前设置标志，真正设备资源的确定性回收仍受运行时与对象生命周期约束。

## `native` 后端（默认）

[engine/native.py](../../src/jingshe/engine/native.py) 加载 pybind11 扩展模块 `jingshe_kernel`。它先从普通导入路径尝试，再把仓库的 `native/build/py/Release` 加入 `sys.path`；导入前设置 OpenVINO DLL 搜索目录，并尽量按 `OPENVINO_TOKENIZERS_PATH_GENAI` 约定登记 `openvino_tokenizers` 扩展库。

`NativeBackend.load` 调用 C++ `make_openvino_backend().load(path, alias, device)`，读取相邻 `config.json` / `generation_config.json` / `tokenizer_config.json` 得到 `chat_template`、EOS token id、`max_position_embeddings` 和 `model_type`。配置中的 `max-context` 始终覆盖元数据上限。

`NativeModel.stream_detailed()` 启动后台线程调用 C++ `generate_detailed`。回调在每次 token 时重新取得 GIL、组装事件并放进线程队列；Python 生成器从队列取出。取消调用 `stream.cancel()` 设置标志，C++ 回调观察到后返回 false 并停止。迭代结束读取详情字典填充 `GenerationResult`；`ok=false` 且错误包含 `exceeding max context` 转 `ContextLengthError`，其余原生失败转 `ModelInferenceError`。`tokenize` / `detokenize` 转发到 C++ 的 CPU 编译 IR。

### 模型包要求

`model` 指向目录（目录本身或 XML 的父目录）并至少含：

- `openvino_model.xml` + `openvino_model.bin`：stateful KV 自回归 LLM IR，输入顺序 `input_ids` / `attention_mask` / `position_ids`（i64），可选第四个 `beam_idx`（i32）；输出第 1 个 tensor 为每个 token 的词表 logits（float）。
- `openvino_tokenizer.xml` + `.bin` 与 `openvino_detokenizer.xml` + `.bin`：两者均在 CPU 上编译。tokenizer 接收字符串 tensor 输出 i64 token ids；detokenizer 接收单个序列 i64 ids 输出字符串。缺少任一会加载失败。
- 推荐附带源模型 `config.json`、`generation_config.json` 与带 `chat_template` 的 `tokenizer_config.json`。否则使用默认上限 4096、默认 EOS `{151645, 151643}`、无模板（ChatML 回退）且模型不支持 thinking 开关。

### 原生生成语义

- 每个请求新建 `InferRequest` 与该请求专属 KV。第一步送入整个已 tokenize 的提示，其后每步送一个新 token 和对应绝对位置；在 NPU 上 `attention_mask` 长度为已有 KV 加当前 token（全 1），在其它设备只给当前步 `seq_len` 个 1。
- `max_context` 由显式配置与内核约束共同决定允许的输出量：提示 token 数 ≥ `max_context` 直接报上下文超限；`max_tokens` 还受剩余上下文限制。达到 token 上限/剩余上下文时为 `finish_reason="length"`，遇到请求配置的 `eos_token_ids` 为 `stop`，取消为 `cancelled`，异常为 `error`。
- 生成为同步逐步 `infer()`（每请求一个共享 `compiled_` 创建的请求；模型内部有互斥保护）；没有 continuous batching、投机解码或跨请求 GPU/NPU 批处理。本机 NPU 曾观察到约数秒/token 的同步延迟，不能按 GPU 吞吐估算。
- 每步对完整已生成 id 序列 detokenize，仅发出相对上次稳定输出的新增后缀；尾部可能不完整的 UTF-8（U+FFFD）会暂缓直到后续 token 补齐。EOS token 本身不进入正文。
- prefill 时间计第一步推理，decode 时间从首步后到结束，TTFT 从进入生成到首个事件完成；报告 token 数是内核真实计数。
- NPU 路径不直接编译动态 `(?,?)` IR：当设备字符串含 `NPU` 时设置 `NPU_USE_NPUW=YES`、`NPUW_LLM=YES`、从 rank-4 `ReadValue` 状态推导 batch/seq 轴（本机 `[?,8,0,128]` → batch 0、seq 2），设 `NPUW_LLM_MAX_PROMPT_LEN=1024`、`NPUW_LLM_MIN_RESPONSE_LEN=128`，再 `compile_model`。其它设备不附加这些属性，仍采用原始动态输入。

### 采样与 logprobs

采样循环 `sample_token` 在 host 侧读取输出的 raw float logits，对应 `jesdga95/basalt` 的 CUDA host sampler 语义：

1. `logit_bias` 加到 raw logits；若 `penalty_last_n` 窗口内有历史（提示+已生成），按出现次数应用 repetition/presence/frequency 惩罚。
2. `temperature <= 0` 为贪心（bias 与惩罚仍生效，有限值同分取小 id）。
3. 其它情况按 logit 降序、id 升序排序并截 top-k（`top_k<=0` 或 ≥词表为关闭；`top_k` 可大于 64，API 高级采样规则另行限制）。
4. 依次执行 top-a、TFS、locally typical；随后 top-p、min-p。
5. 温度阶段：当 `dynatemp_min != dynatemp_max` 时，依幸存集合归一化熵和 `dynatemp_exponent` 插值出动态温度，否则用固定温度；除以温度；`smoothing_factor>0` 时按 `smoothing_curve` 二次/三次重排相对最大值的 logits。
6. XTC 使用 Philox 独立 purpose 3 决定是否触发，读取**温控与平滑之后**的概率，按 `xtc_probability` 丢弃概率 ≥ `xtc_threshold` 的前缀，但至少保留一个候选。
7. 对最终候选 softmax 并按 Philox purpose 0 的均匀随机数分类抽样。两者共享 seed 但 counter/purpose 分离。

Philox4x32-10 在 host 复刻：seed 为 `0..2^64-1`，`seed=-1`（请求省略）使用随机熵；每条 token 的 counter 为已生成序号。相同 seed 下贪心与采样仍使用同一条处理链的确定性输入。

`logprobs` 是独立的 raw-head 诊断输出：对**未经 bias、惩罚、过滤、缩放或温度**的原始 logits 做自然对数 softmax（仅有限 logits）。`top_logprobs` 取 raw logits 降序、同分小 id 的候选及其 raw 对数概率。它们不改变采样选择，原始 logits 是 NaN/Inf 时 Infinity 会由 JSON 层处理；PyTorch/NumPy 的 log_softmax 数值细节未在真实模型逐值对拍。

## `openvino` 后端（Python 探测）

[engine/openvino.py](../../src/jingshe/engine/openvino.py)：`available()` 导入 `openvino`、创建 `ov.Core()`、列设备；未安装、无设备分别返回原因。`load()` 检查模型路径后调用 `core.compile_model(path, device, {"PRECISION": _PRECISION[precision]})`（FP16/FP32/INT8/INT4），错误包为 `ModelLoadError`。它只完成探测与编译，`generate()` 当前抛错误提示使用 `native`；没有 tokenizer。依赖 `uv pip install -e ".[openvino]"`（`openvino>=2024.4`），NPU 还需运行库插件/驱动。

## `mock` 后端

[engine/mock.py](../../src/jingshe/engine/mock.py)：`available()` 恒成功；无需设备，不读权重。`max-context` 记录在模型上但 mock 不因它拒绝。`MockModel` 支持按字符 tokenize/detokenize（Unicode codepoint），`_complete` 取提示尾部生成 `[mock:<别名>] echo: …`（最多 200 字符）。详细流每 5 个字符一个事件，截断到 `max_tokens` 字符时 `finish_reason="length"`，否则 `stop`；可被取消；请求 logprobs 时给固定 mock 值。它用于服务、队列、API 和 UI 联调，不代表真实语言模型质量或性能。

## 新增后端

1. 在 `src/jingshe/engine/<vendor>.py` 实现 `Backend`/`LoadedModel`（含详细流、tokenizer 能力）。
2. 注册进 [engine/registry.py](../../src/jingshe/engine/registry.py) 的 `_BACKENDS`。
3. 把名称加入 [config.py](../../src/jingshe/config.py) 的 `ModelConfig.backend` 枚举与文档。
4. 若要 C++ 实现，在 `native/src/` 添加实现、在 `native/include/jingshe/backend.h` 声明工厂、在 [native/CMakeLists.txt](../../native/CMakeLists.txt) 用 option 开关并接入 `bindings.cpp`。
5. 增加单元/集成测试：可用性、加载失败、契约流、取消、上下文映射与 HTTP 状态；真机能力另做受控冒烟，不冒充自动测试。

原生构建命令、典型故障和发布前检查见 [development.md](development.md)。
