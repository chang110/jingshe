# 配置

配置文件是 JSON，默认路径 `jingshe_config.json`（`jingshe -c <path>` 可覆盖）。加载入口 [config.py](../../src/jingshe/config.py) 的 `load_config()`，用 pydantic 校验成 `ServiceConfig`。

## 顶层字段

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `version` | int | `1` | 配置格式版本，目前只接受 `1` |
| `models` | array | `[]` | 模型条目列表，见下 |
| `server` | object | 见下 | 服务监听与鉴权 |
| `log-level` | string | `info` | `debug` / `info` / `warning` / `error`，同时用于 uvicorn |

`server` 子字段：

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `host` | string | `127.0.0.1` | 监听地址 |
| `port` | int | `8080` | 监听端口，1–65535 |
| `api-keys` | array | `[]` | 允许的 Bearer token 列表；空数组表示不鉴权 |

## 模型条目

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `model` | string | 必填 | 模型包路径；`native` 需 OpenVINO 导出目录（见 [backends.md](backends.md)） |
| `alias` | string | 文件名去扩展名 | 对外暴露的模型名，即 API 里的 `model` 字段 |
| `backend` | string | `native` | `native`（C++ 内核，可生成）/ `openvino`（Python 探测与编译，生成未实现）/ `mock` |
| `device` | string | `NPU` | OpenVINO 设备名：`NPU` / `GPU` / `CPU` / `AUTO` / `MULTI:{...}` |
| `precision` | string | `fp16` | `fp16` / `fp32` / `int8` / `int4`；仅 Python `openvino` 后端用它设置编译精度，`native` 直接按 IR 自带精度编译 |
| `max-context` | int | `4096` | 上下文上限，1–1000000 |
| `device-id` | int | `0` | 多设备场景下的设备序号 |

字段名接受 snake_case（`max_context`、`device_id`、`api_keys`、`log_level`），两种写法都能用。

## 校验规则

- **未知字段直接报错**（`extra="forbid"`）。拼错键名会在启动时失败并打印 pydantic 的错误详情，而不是被静默忽略。
- **别名唯一**。两个条目算出同一个别名时，`Engine` 构造抛 `ValueError: duplicate model alias in configuration`。
- **枚举封闭**。`backend`、`precision`、`version`、`log-level` 只接受列出的值。
- **路径不校验存在性**。配置阶段只查类型和范围；`model` 路径是否存在要到加载时才知道，失败表现为 `/v1/chat/completions` 返回 503，`doctor` 里表现为 `[fail] model ...`。

## 示例

单模型 + OpenVINO（[jingshe_config.example.json](../../jingshe_config.example.json)）：

```json
{
  "version": 1,
  "log-level": "info",
  "models": [
    {
      "model": "models/qwen3-4b-openvino",
      "alias": "qwen3",
      "backend": "openvino",
      "device": "NPU",
      "precision": "int4",
      "max-context": 8192
    }
  ],
  "server": { "host": "127.0.0.1", "port": 8080, "api-keys": [] }
}
```

无 NPU 环境的开发配置（全 mock，带鉴权）：

```json
{
  "version": 1,
  "models": [
    { "model": "models/tiny-a", "backend": "mock", "alias": "tiny-a" },
    { "model": "models/tiny-b", "backend": "mock" }
  ],
  "server": { "port": 8080, "api-keys": ["local-dev-key"] }
}
```

第二个条目没写 `alias`，对外名字取自文件名，即 `tiny-b`。

## 命令行

```
jingshe [-c CONFIG] {doctor,serve,version}
```

`-c/--config` 是全局参数，必须放在子命令**前面**：`jingshe -c other.json doctor`，写成 `jingshe doctor -c other.json` 不会被识别。

| 子命令 | 行为 | 退出码 |
| --- | --- | --- |
| `doctor` | 逐个后端调 `available()`，再逐个模型尝试加载，每行一个结论 | 全通过 0；有失败 1；配置缺失或非法 2 |
| `serve` | 配置日志级别后启动 uvicorn | 正常退出 0 |
| `version` | 打印版本号 | 0 |

`doctor` 会**真正加载模型**（占用设备和内存），`/health` 不会。想只看状态不占资源，用 `/health`。
