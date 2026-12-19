# 架构

## 分层

```
HTTP 客户端（OpenAI SDK / curl）
        │
        ▼
server/app.py ── FastAPI 路由、OpenAI 报文编解码、SSE、鉴权
        │  只依赖 engine 的契约类型
        ▼
engine/registry.py ── Engine：别名 → 模型，懒加载 + 线程安全 + 错误缓存 + 健康状态
        │
        ▼
engine/base.py ── Backend / LoadedModel 抽象契约、GenerationParams、异常体系
        │
   ┌────┴─────┐
   ▼          ▼
openvino.py  mock.py ── 各自把契约落到具体运行时
   │
   ▼（规划中）
native/ ── C++ 内核：设备内存、KV cache、采样器
```

原则：**上层只认契约，不认运行时**。`server` 层不知道 OpenVINO 存在，`engine` 层不知道 HTTP 存在。加一个 NPU 厂商只新增一个 `Backend` 实现，不动路由和配置结构。

C++ 侧 [backend.h](../../native/include/jingshe/backend.h) 是同一份契约的镜像（`ModelSpec` / `GenerationParams` / `Model::generate` / `Backend::load`），两边字段名一一对应。改任意一侧时要同步另一侧，否则未来绑定原生内核时会对不上。

## 模块职责

### config.py

`load_config(path)` 读 JSON，用 pydantic 校验成 `ServiceConfig`。三类模型：`ServiceConfig`（version / models / server / log-level）、`ServerConfig`（host / port / api-keys）、`ModelConfig`（单个模型的路径、别名、后端、设备、精度、上下文长度）。

`ModelConfig.name` 是对外别名：显式 `alias` 优先，否则取 `Path(model).stem`。字段同时支持 snake_case 和配置里的 kebab-case（`max-context` / `device-id` / `api-keys` / `log-level`），靠 `populate_by_name`。

字段集是封闭的（`extra="forbid"`），拼错的键直接报错而不是被忽略——配置错误应当在启动时暴露，不要等到请求时。

### engine/base.py

契约本身：

- `Backend.available() -> (bool, str)`：运行时是否可用，不可用时给出原因（缺库、缺驱动、无设备）。供 `doctor` 和 `/health` 使用，**不加载权重**。
- `Backend.load(config) -> LoadedModel`：把模型编译/装载到指定设备。
- `LoadedModel.generate(prompt, params) -> str`、`LoadedModel.stream(prompt, params) -> Iterator[str]`、`LoadedModel.chat(messages, params) -> str`、`LoadedModel.close()`。
- `chat()` 有默认实现：把消息按 `role: content` 逐行拼成 prompt。有 chat template 的后端应覆写它。
- 异常：`JingsheError`（基类）、`ModelNotFoundError`（别名不存在）、`ModelLoadError`（权重或运行时不可用）。HTTP 层按类型映射状态码，因此新增异常类型时要同时决定状态码。

`GenerationParams` 是后端无关的采样参数（`max_tokens` / `temperature` / `top_p` / `stop` / `extra`）。运行时专有的参数走 `extra`，不要污染公共字段。

### engine/registry.py

`Engine` 持有配置、后端实例、已加载模型和加载错误，是唯一允许触碰 `LoadedModel` 生命周期的地方。

- `get(alias)`：命中缓存直接返回；命中错误缓存直接抛 `ModelLoadError`；否则加锁加载，成功后缓存。**加载失败会被记住**，同一进程内不会重试——避免每个请求都去重试一个必然失败的编译。要重试就重启进程。
- `health()`：返回每个模型的状态字符串，**不触发加载**，所以 `/health` 可以频繁调用。
- 构造时校验别名唯一，重复直接 `ValueError`。

### engine/native.py

`NativeBackend` 包装 pybind11 模块 `jingshe_kernel`（见 [backends.md](backends.md) 的原生内核现状）：`available()` / `load()` 直接转发给 C++ 的 `Backend`；`NativeModel.stream()` 起一个线程跑 C++ `generate()`，token 回调写入 `queue.Queue`，Python 生成器从队列取出并逐段 yield。C++ 侧异常在线程里捕获后经队列重抛为 `ModelLoadError`。模块未构建时 `available()` 返回 `(False, "jingshe_kernel module not built ...")`，`load()` 抛 `ModelLoadError`。

### engine/openvino.py

`available()` 导入 `openvino`、建 `ov.Core()`、列出可用设备；`load()` 检查路径存在，再按 `precision` 映射成 OpenVINO 的 `PRECISION` 属性去 `compile_model`。任何底层异常都包装成 `ModelLoadError`，并把设备名带进消息里。

`generate()` 目前抛 `ModelLoadError` 并提示改用 mock 或 native：自回归生成只在原生内核里（见 [backends.md](backends.md)）。

### engine/mock.py

确定性输出，用于无 NPU 环境下跑通服务、写测试、验证配置。`chat()` 取最后一条用户消息，输出 `[mock:<别名>] echo: <内容>`；`stream()` 按 8 字符切片，用来验证 SSE 分片。

### server/app.py

`create_app(config, engine=None)` 建应用，engine 挂在 `app.state` 上，测试可以注入。路由：`/health`（无鉴权）、`/v1/models`、`/v1/chat/completions`（后两者受鉴权依赖保护）。

`authorize` 依赖只在 `server.api-keys` 非空时生效，空列表等于不鉴权（本地开发默认）。

流式响应由 `_stream()` 生成器驱动：每个后端产出的片段包成一个 `chat.completion.chunk`，末尾补一个 `finish_reason: "stop"` 的空 delta，最后 `data: [DONE]`。后端在流中途抛 `JingsheError` 时，发一个 error chunk 再收尾——此时 HTTP 状态码已经是 200，错误只能体现在流内。

## 请求链路

以一次非流式 `POST /v1/chat/completions` 为例：

1. pydantic 解析请求体，多余字段忽略（兼容客户端多带的参数）。
2. `engine.get(model)` 解析别名；未配置 → `ModelNotFoundError` → HTTP 404；加载失败 → `ModelLoadError` → HTTP 503。
3. 请求体转成 `ChatMessage` 列表 + `GenerationParams`（`max_tokens` 缺省 256）。
4. `model.chat(messages, params)` 拿到文本。
5. 组装 OpenAI 报文返回，`usage` 目前是占位值。

流式走同一条路径，只是第 4 步换成 `model.stream()` 并逐片段编码。

## 并发与错误模型

- **加载串行、推理并发**：加载在 `Engine` 的锁内，避免两个请求同时编译同一模型；已加载模型的调用不加锁，由后端自身负责线程安全（OpenVINO 的 `CompiledModel` 可并发 infer，若后端持有可变状态需自行加锁）。
- **错误分两类**：`ModelNotFoundError` / `ModelLoadError` 由路由捕获并映射成 404 / 503（带 `detail`）；其余 `JingsheError` 走全局 exception handler，返回 500 与 `{"error": {...}}` 结构。FastAPI 的 `HTTPException` 保持框架默认的 `{"detail": ...}`。
- **进程级**：`Engine.close()` 释放所有已加载模型；uvicorn 关闭时目前没有挂钩，长驻服务需要注意显式清理。

## 已知限制

- `usage.prompt_tokens` 恒为 0，`completion_tokens` 用空白分词近似——没有 tokenizer。
- `finish_reason` 恒为 `stop`，mock 的 `max_tokens` 截断不会报 `length`。
- 没有请求排队、批处理和指标采集；一个慢请求会独占一个 uvicorn worker 线程。
- 只支持 `/v1/chat/completions`，没有 embeddings、补全接口和 Anthropic 兼容层。
