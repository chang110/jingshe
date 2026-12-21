# jingshe

NPU 推理服务：对外提供 OpenAI Chat Completions / Completions 与 Anthropic Messages 兼容的 HTTP API，对内是可插拔的 NPU 运行时（`native` OpenVINO 后端、Python `openvino` 探测后端与 `mock`）。服务层用 Python（FastAPI），内核层用 C++（`native/`）；自回归、采样、tokenizer 与 logprobs 都在原生内核中执行。

[English](#english) · [中文文档](docs/zh/)

---

## 文档

| 文档 | 内容 |
| --- | --- |
| [架构](docs/zh/architecture.md) | 分层、模块职责、请求链路、并发与错误模型 |
| [配置](docs/zh/configuration.md) | 配置文件逐字段说明、校验规则、示例 |
| [接口](docs/zh/api.md) | HTTP 接口、请求/响应字段、流式、鉴权、错误码 |
| [后端](docs/zh/backends.md) | 后端契约、OpenVINO/mock 实现、模型包要求、新增后端步骤 |
| [开发](docs/zh/development.md) | 环境准备、测试、原生内核构建、`doctor` 排障 |
| [控制台](docs/zh/web-ui.md) | 内置 Web 界面：概览、对话、模型、工具与参数目录 |

## 目录

```
src/jingshe/
  __main__.py            # python -m jingshe
  cli.py                 # jingshe doctor | serve | version
  config.py              # JSON 配置加载与校验
  engine/
    base.py              # Backend / LoadedModel / GenerationStream 契约、采样参数、异常
    registry.py          # Engine：别名解析、懒加载、pause/sleep/unload 生命周期
    runtime.py           # ModelGate 优先级准入队列与 Metrics 计数/直方图
    template.py          # 模型 chat_template（Jinja2）渲染与 token 计数
    parsers.py           # 流式 stop 匹配、thinking 拆分、tool_call 解析
    openvino.py          # Python OpenVINO 后端（仅设备探测与编译）
    native.py            # 原生 C++ 内核后端（jingshe_kernel，OpenVINO 生成）
    mock.py              # mock 后端（确定性输出，无需 NPU）
  server/
    app.py               # HTTP 路由、SSE、控制接口与错误响应
    generation.py        # 请求校验/模板渲染、输出装配、取消与指标记录
    schemas.py           # OpenAI / Anthropic 请求体
    webui.py             # 参数目录（由请求体 schema 生成）与静态资源挂载
    static/              # Web 控制台：index.html / app.css / app.js / chat.js / params.js
native/
  CMakeLists.txt
  include/jingshe/backend.h   # 内核侧契约，与 Python 层一一对应
  src/bindings.cpp            # pybind11 绑定，产出 jingshe_kernel 扩展模块
  src/mock_backend.cpp        # mock 内核后端
  src/openvino_backend.cpp    # OpenVINO 自回归生成内核（CPU / NPU）
tests/                         # pytest：配置、引擎、内核绑定、HTTP API
jingshe_config.example.json    # 配置模板
```

## 快速开始

```powershell
uv venv .venv
uv pip install -e ".[dev]"                  # 需要 OpenVINO：uv pip install -e ".[dev,openvino]"
Copy-Item jingshe_config.example.json jingshe_config.json
.venv\Scripts\jingshe.exe -c jingshe_config.json doctor
.venv\Scripts\jingshe.exe -c jingshe_config.json serve
```

没有 NPU、也没装 OpenVINO 时，把配置里模型条目的 `backend` 改成 `mock`，整条 HTTP 链路依然可跑通。

## 当前状态

已完成：配置校验、后端抽象与懒加载、`doctor` 自检；OpenAI Chat Completions / Completions、Anthropic Messages 及 SSE 流式；模型自己的 Jinja2 `chat_template`、thinking 输出、`<tool_call>` 工具调用解析、客户端取消；真实 tokenizer 计数（`native` 与 `mock`；不提供 tokenizer 的模型回退为字符数）；stop 序列、logprobs 与 `logit_bias`；基座为 `jesdga95/basalt` 的采样链（惩罚、top-k、top-a、TFS、typical、top-p、min-p、dynamic temperature、smoothing、XTC、Philox）；每模型 `max-num-seqs` 准入队列与超时、pause/resume、sleep/wake、load/unload；请求/排队/模型状态指标与 `/metrics` Prometheus 文本；内置 Web 控制台（`/ui/`）提供概览、对话、模型生命周期、分词工具与由请求体 schema 生成的参数目录。

已知限制：Python `openvino` 后端仍只做设备探测与编译，不生成 token；OpenAI 仅支持 `n=1`、自动或关闭工具选择；Anthropic 的 `budget_tokens` 不映射为独立长度上限；未做真实 NPU 上的多样本数值对照；取消被观测到后原生推理循环会尽快停止。

---

## English

jingshe is an NPU inference service: OpenAI Chat Completions / Completions and Anthropic Messages compatible HTTP APIs in front, a pluggable NPU runtime behind (`native` OpenVINO backend, Python `openvino` probe backend and `mock`). The service layer is Python (FastAPI); the kernel layer is C++ (`native/`), where generation, sampling, tokenization and logprobs execute.

Reference project: [jesdga95/basalt](https://github.com/jesdga95/basalt) (C++ engine + Python serve layer, OpenAI-compatible API, JSON config, `doctor` self-check). This project keeps that structure and swaps the NVIDIA GPU for Intel NPU/OpenVINO.

### Docs

| Doc | Contents |
| --- | --- |
| [Architecture](docs/en/architecture.md) | Layering, module responsibilities, request path, concurrency and error model |
| [Configuration](docs/en/configuration.md) | Every config field, validation rules, examples |
| [API](docs/en/api.md) | HTTP endpoints, request/response fields, streaming, auth, error codes |
| [Backends](docs/en/backends.md) | Backend contract, OpenVINO/mock implementations, model package requirements, adding a backend |
| [Development](docs/en/development.md) | Environment setup, tests, native kernel build, `doctor` troubleshooting |
| [Web console](docs/en/web-ui.md) | Built-in UI: overview, chat, models, tools and the parameter catalog |

### Quick start

```powershell
uv venv .venv
uv pip install -e ".[dev]"                  # with OpenVINO: uv pip install -e ".[dev,openvino]"
Copy-Item jingshe_config.example.json jingshe_config.json
.venv\Scripts\jingshe.exe -c jingshe_config.json doctor
.venv\Scripts\jingshe.exe -c jingshe_config.json serve
```

Without an NPU or OpenVINO installed, set `backend` to `mock` in a model entry and the whole HTTP path still runs.

### Status

Done: config validation, backend abstraction and lazy loading, `doctor`; OpenAI Chat Completions / Completions, Anthropic Messages and SSE streaming; the model's own Jinja2 `chat_template`, thinking output, `<tool_call>` parsing and client cancellation; tokenizer-based token counts (`native` and `mock`, with a character-count fallback for models without a tokenizer); stop sequences, logprobs and `logit_bias`; a sampling chain ported from `jesdga95/basalt` (penalties, top-k, top-a, TFS, typical, top-p, min-p, dynamic temperature, smoothing, XTC, Philox); per-model `max-num-seqs` admission queues with timeouts, pause/resume, sleep/wake and load/unload; request/queue/model metrics and `/metrics` in Prometheus text format; a built-in web console at `/ui/` with an overview, chat, model lifecycle, tokenizer tools and a parameter catalog generated from the request schemas.

Known limits: the Python `openvino` backend only probes devices and compiles, it does not generate; OpenAI supports `n=1` and automatic or disabled tool choice only; Anthropic `budget_tokens` is not mapped to a separate length limit; sampling variants have not been numerically compared against basalt on real NPU hardware; cancellation is cooperative and stops the native loop as soon as it is observed.
