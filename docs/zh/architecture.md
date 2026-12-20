# 架构

## 分层

```
HTTP 客户端（OpenAI SDK / Anthropic SDK / curl）
        │
        ▼
server/app.py ── 路由、SSE、控制接口、错误响应、鉴权
        │  server/schemas.py ── pydantic 请求模型
        │  server/generation.py ── 校验、模板渲染、输出解析、取消、指标观察
        ▼
engine/registry.py ── Engine：别名 → 模型、懒加载、休眠/暂停/卸载、健康状态、Prometheus 文本
        │  engine/runtime.py ── ModelGate 准入队列、租约、Metrics
        │  engine/template.py ── 模型 chat_template 渲染
        │  engine/parsers.py ── stop 序列、推理区段、工具调用解析
        ▼
engine/base.py ── Backend / LoadedModel / GenerationStream 契约、GenerationParams、异常
        │
   ┌────┼──────────┐
   ▼    ▼          ▼
 mock.py openvino.py native.py ── 将契约落到具体运行时
                         │
                         ▼
 native/ ── C++ 内核：OpenVINO 自回归循环、KV cache、C++ 采样链、tokenizer、logprobs
```

规则是**上层只认契约，不认运行时**：路由不直接判断模型是不是 OpenVINO，后端也不处理 HTTP。新增 NPU 后端只增加一个 `Backend` 实现和注册项，不改变 API 报文。C++ 头文件 [backend.h](../../native/include/jingshe/backend.h) 镜像 Python 契约，见 [backends.md](backends.md)。

## 模块职责

### `config.py`

`load_config(path)` 读取 JSON，用 pydantic 校验为 `ServiceConfig`：`version`、`models`、`server`、`log-level`、`default-priority`。`ModelConfig` 包括模型路径、别名、后端、设备、精度、上下文上限、`device-id`、并发与排队设置。字段集封闭（`extra="forbid"`），同时接受 snake_case 与 kebab-case 别名。完整字段见 [configuration.md](configuration.md)。

`ModelConfig.name` 是接口看到的别名：显式 `alias` 优先，否则为模型路径最后一段的文件名（目录也取名称，不附加扩展名）。

### `engine/base.py`

- `Backend.available() -> (bool, str)` 不加载权重；`Backend.load(config) -> LoadedModel` 编译模型。
- `LoadedModel` 提供文本级 `generate` / `stream`、token 级 `stream_detailed() -> GenerationStream`、`chat()` 默认实现、`tokenize()` / `detokenize()`、`close()`。`stream_detailed()` 的默认适配器把文本片段包装为 `TokenEvent`，原生与 mock 后端覆写它以报告真实 token 数、耗时与 logprobs。
- `GenerationStream` 是 token 事件迭代器，迭代结束后 `stream.result` 给出 `GenerationResult`：`ok/cancelled/finish_reason/error`、prompt/completion token 数、prefill/decode/TTFT 毫秒和缓存 token。
- `GenerationParams` 统一携带采样参数、bias/stop 等；`TokenEvent` 可带 token id、选定 token 的 logprob 和 top 候选。C++ `GenerationParams` / `TokenEvent` / `GenerationResult` 是同一契约的原生版本。
- 异常是可映射的错误：`ModelNotFoundError`(404)、`ContextLengthError`(400)、`ModelBusyError`(409)、`QueueFullError`(429)、`ModelPausedError`/`QueueTimeoutError`/`ModelLoadError`(503)、`ModelInferenceError`(500)。请求错误在服务层另以 `RequestError` 表示。

### `engine/registry.py` 与 `engine/runtime.py`

`Engine` 是唯一管理 `LoadedModel` 生命周期的地方。它持有每个别名的 `ModelGate`、懒加载模型、加载错误、休眠集合和进程级 `Metrics`。

- `get(alias)` 命中模型直接返回；命中错误缓存继续抛 `ModelLoadError`。首次加载在锁内进行，避免并发编译同一模型。失败的 `ModelLoadError` 被记住，直到显式 `unload` 清除。加载不自动恢复休眠模型，也不触发暂停检查；准入在 `ModelGate`。
- `pause` 对门控置暂停并唤醒等待者，让新请求立即得到 `ModelPausedError`；已在运行的请求不被中断。`resume`（HTTP `/wake` 调用）解除暂停。`sleep` 关闭空闲已加载模型并标记休眠；`wake` 清除休眠/暂停标记但不立即编译。`load` 拒绝休眠模型；`unload` 清除模型和错误缓存。`unload`、`sleep` 遇到运行中或排队中的请求抛 `ModelBusyError`。
- `health()` 绝不加载权重：已加载为 `loaded`，休眠为 `asleep`，错误为 `error: …`，否则调用后端 `available()` 得 `ready` 或 `unavailable: …`。顶层 `loaded` 反映是否有任一就绪模型。
- `ModelGate.acquire(ticket)` 保证每模型同时运行数不超过 `max-num-seqs`；等待队列按优先级（数字越大越先）排序，同优先级 FIFO。`max-queue` 统计等待者而非运行者，`0` 表示无队列长度上限；`queue-timeout-ms` 只约束等待时间，`0` 表示无限等待。`Lease` 由上下文管理器释放槽位，取消可作用于排队者或在生成回调时协作停止。
- `Metrics` 保存在内存中，按标签累计请求/错误/吞吐计数器、延迟/速率直方图，并提供 JSON 快照和 Prometheus 文本格式渲染。

### `engine/template.py`

读取模型包 `tokenizer_config.json` 中的 `chat_template`，用 `ImmutableSandboxedEnvironment` 编译渲染；模板异常、没有 `enable_thinking` 的模型启用 thinking、非法消息或只含图片等非文本内容都成为可映射到 400 的 `TemplateError`。无模板的后端走内置 ChatML 回退。`normalize_messages` 归一 `developer → system`、文本 content parts、assistant `reasoning_content`/`tool_calls` 和 tool 关联字段。`render_and_count` 在模型具备 tokenizer 时立即编码渲染后的提示，返回文本与真实 token id；tokenizer 不可用或失败属于请求预处理错误。

### `engine/parsers.py`

`StopMatcher` 跨片段匹配客户端 stop 并保留可能是部分匹配的尾部；`ReasoningSplitter` 处理 ` thinking`/`</think>` 并把推理和正文分流；`ToolCallParser` 识别 `<tool_call>…</tool_call>` 中的 `name` 与 `arguments`，可以跨 token，非法 JSON 不当成已确认工具调用。服务层把它们组合进 `OutputAssembler`，为 OpenAI 和 Anthropic 生成不同增量。

### 后端

- `engine/native.py`：加载 pybind11 扩展 `jingshe_kernel`，转发模型加载/关闭与 tokenizer；`_NativeStream` 在后台线程调用 C++ `generate_detailed`，经线程安全队列向生成器交付 `TokenEvent`，结束后用返回值填充 `GenerationResult`。取消标志由回调轮询，遇到原生上下文或 prompt 窗口超限转成 `ContextLengthError`，其它原生错误转成 `ModelInferenceError`。读取模型元数据（模板、EOS）；有效上下文取配置 `max-context` 与内核报告容量的较小值，提示另受内核编译的 prompt 窗口约束。
- `engine/openvino.py`：Python OpenVINO 设备探测与 `compile_model` 封装；当前 `generate()` 明确报不支持，真实生成走 `native`。
- `engine/mock.py`：确定性后端，不需设备；支持字符级 tokenizer、详细流式 mock logprobs、分片与取消，用于配置、HTTP、队列和指标测试。

## 请求链路

以 `POST /v1/chat/completions` 为例：

1. pydantic 校验基本字段；格式/校验错误经处理器变成符合对应协议的 400。控制面与 `/tokenize` 等也使用相同 OpenAI 形状的错误映射。
2. `generation.prepare_chat` 解析模型别名（不存在 → 404），检查模型加载状态，校验采样参数、stop、工具选择与 thinking 条件；按模型 tokenizer 渲染消息和工具模板，得到提示文本、token id、启用 thinking 的标记和采样参数。
3. 请求在对应 `ModelGate` 排队取得租约；暂停、队列满、超时分别成为 503/429/503。等待时间计入指标。
4. 原生后端调用 C++ `generate_detailed`；prefill 建立该请求自己的 KV，随后自回归解码与采样；每个 token 只交付新增的稳定 UTF-8 文本及可选 raw logprobs/top 候选。
5. `OutputAssembler` 处理 stop、推理和工具内容，生成 OpenAI chat/completion 或 Anthropic 内容块。非流式一次收集；SSE 在生成过程中发送增量，并在客户端断开时 cancel 租约中的流、排空后台线程和记录取消。
6. 正文结束原因取 `stop` / `length` / `tool_calls`，映射到 Anthropic 的 `end_turn` / `max_tokens` / `stop_sequence` / `tool_use`；usage、timings 来自内核计数和墙钟/阶段计时。最终 `RequestObserver` 记录延迟、token、完成原因或错误。

## 并发与错误模型

- **加载串行，推理有界并发**：`Engine` 的锁保护模型加载、卸载与元数据表；每个模型的门控把实际推理限制在 `max-num-seqs`，允许不同模型同时运行。原生后端内部对共享设备/模型状态的访问自行串行化；KV 属于每个请求。
- **两个协议两套外壳**：OpenAI 路径错误为 `{"error":{message,type,param,code}}`，Anthropic 路径为 `{"type":"error","error":{type,message}}`。流开始前由异常处理器选择 HTTP 状态；流开始后的错误进入 SSE 流。`/metrics` 的取消计数属于内部结果，不要求真的返回一个 499 HTTP 响应。
- **进程级**：`Engine.close()` 释放加载模型；测试或嵌入方可显式调用。重启清空指标、错误缓存和模型。
- 吞吐/延迟计数按服务端观察区间计量；真实硬件的同步推理等待包含在 decode 或 TTFT 中，不能把异步调度时间误当设备计算时间。

## 已知限制

- Python `openvino` 后端仍只做设备探测与编译，不产出 token；NPU/CPU 生成需 `native` 构建与模型包。
- OpenAI `n` 仅支持 1；工具选择只支持自动或关闭；Anthropic `budget_tokens` 不映射为独立长度限制。
- 每模型队列是单进程内线程门控，不是跨进程分布式调度器；`/metrics` 不持久化。
- 当前流式 logprobs 以服务层产出文本片段为单位，不是每个 BPE token 一个 OpenAI chunk 的保证；多采样数值尚未在真实 NPU 与 basalt 对照。
- 没有 embeddings、批量推理、模型热加载自动重试或跨进程指标聚合。
