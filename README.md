# jingshe

NPU 推理服务：对外是 OpenAI 兼容的 HTTP API，对内是可插拔的 NPU 运行时（当前提供 OpenVINO 后端与 mock 后端）。服务层用 Python（FastAPI），内核层用 C++（`native/`），两层共用同一份后端契约，方便把推理逐步下沉到原生内核。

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

## 目录

```
src/jingshe/
  __main__.py            # python -m jingshe
  cli.py                 # jingshe doctor | serve | version
  config.py              # JSON 配置加载与校验
  engine/
    base.py              # Backend / LoadedModel 契约、GenerationParams、异常
    registry.py          # Engine：别名解析、懒加载、健康状态
    native.py            # 原生 C++ 内核后端（jingshe_kernel，OpenVINO 生成）
    openvino.py          # Python OpenVINO 后端（设备探测 + 模型编译，生成未实现）
    mock.py              # mock 后端（确定性输出，无需 NPU）
  server/
    app.py               # FastAPI 应用与路由
    schemas.py           # OpenAI 兼容请求体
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

已完成：配置校验、后端抽象、模型懒加载注册、OpenAI 兼容接口（含 SSE 流式）、`doctor` 自检、mock 后端全链路、C++ 内核（mock 后端）及其 pybind11 绑定、`native` 后端的 OpenVINO 自回归生成（CPU 与 Intel NPU，NPU 走 NPUW LLM 编译路径）。

未完成：Python `openvino` 后端的自回归生成（只做设备探测与编译）、chat template（目前按 `role: content` 拼接）、真实 token 计数（`usage` 仍是近似值）、并发调度与指标。

---

## English

jingshe is an NPU inference service: an OpenAI-compatible HTTP API in front, a pluggable NPU runtime behind (OpenVINO today, plus a mock backend). The service layer is Python (FastAPI); the kernel layer is C++ (`native/`). Both share one backend contract so inference can move natively over time.

Reference project: [jesdga95/basalt](https://github.com/jesdga95/basalt) (C++ engine + Python serve layer, OpenAI-compatible API, JSON config, `doctor` self-check). This project keeps that structure and swaps the NVIDIA GPU for Intel NPU/OpenVINO.

### Docs

| Doc | Contents |
| --- | --- |
| [Architecture](docs/en/architecture.md) | Layering, module responsibilities, request path, concurrency and error model |
| [Configuration](docs/en/configuration.md) | Every config field, validation rules, examples |
| [API](docs/en/api.md) | HTTP endpoints, request/response fields, streaming, auth, error codes |
| [Backends](docs/en/backends.md) | Backend contract, OpenVINO/mock implementations, model package requirements, adding a backend |
| [Development](docs/en/development.md) | Environment setup, tests, native kernel build, `doctor` troubleshooting |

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

Done: config validation, backend abstraction, lazy model registry, OpenAI-compatible endpoints (including SSE streaming), `doctor` self-check, full mock backend path, the C++ kernel (mock backend) with its pybind11 binding, and autoregressive OpenVINO generation in the `native` backend (CPU and Intel NPU, with NPU compiled through the NPUW LLM path).

Not done: autoregressive generation in the Python `openvino` backend (it only probes devices and compiles), a chat template (messages are currently joined as `role: content`), real token counts (`usage` is still approximate), scheduling and metrics.
