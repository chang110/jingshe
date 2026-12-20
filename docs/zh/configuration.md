# 配置

配置文件是 UTF-8 JSON，经 Pydantic 校验；未知字段会被拒绝。完整模板见仓库根目录的 [`jingshe_config.example.json`](../../jingshe_config.example.json)。

## 顶层

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `version` | 必填 | 只能是 `1` |
| `models` | `[]` | 模型条目列表，见下 |
| `server` | `{}` | 监听与访问设置 |
| `log-level` | `"info"` | `debug` / `info` / `warning` / `error` |
| `default-priority` | `0` | 整数 `-100..100`，新请求准入时的默认优先级；数值越大越先获得槽位。HTTP 暂未暴露逐请求优先级 |

## `models[]`

| 字段 | 默认值 | 约束与作用 |
| --- | --- | --- |
| `model` | 必填 | 模型包路径。`native` 指向含 `openvino_model.xml/.bin` 与 tokenizer IR 的目录 |
| `alias` | 路径末段 stem | API 中使用的模型名；重复别名使启动失败 |
| `backend` | `"native"` | `native`（C++ 内核，生产生成路径）、`openvino`（Python 探测/编译，不能生成）、`mock` |
| `device` | `"NPU"` | OpenVINO 设备串，例如 `CPU`、`GPU`、`AUTO`、`MULTI:CPU,GPU`；`NPU` 走 NPUW LLM 编译属性 |
| `precision` | `"fp16"` | `fp16` / `fp32` / `int8` / `int4`，配置元数据 |
| `max-context` | `4096` | `1..1000000`。请求的上下文上限；`native` 取它与运行时约束的较小值，截断/拒绝超出有效上下文的请求。NPU 默认静态窗口只有 320，详见[后端](backends.md) |
| `npu-max-prompt-len` | `null` | `null` 或 `64..1000000`。NPUW 静态 prompt 窗口；向上对齐到 64。`null` 时 NPU 3720 用 256、其它用 1024。仅 NPU |
| `npu-min-response-len` | `null` | `null` 或 `64..1000000`。NPUW 静态 response 窗口；向上对齐到 64。`null` 时 NPU 3720 用 64、其它用 128。仅 NPU |
| `npu-tiles` | `null` | `null` 或 `1..8`。强制驱动 `NPU_TILES` 值；`null` 沿用 NPUW 默认（3720 单 tile，本机实测双 tile 更慢）。改变编译图，需重编译缓存。仅 NPU |
| `npu-prefill-hint` | `null` | `null` / `DYNAMIC` / `STATIC`。NPUW prefill 模式提示；`null` 沿用默认（本机实测无差异）。改变编译图，需重编译缓存。仅 NPU |
| `npu-compiler-dq` | `null` | `null` / `true` / `false`。编译器动态量化：`null` 在 NPU 3720 自动关闭、其它沿用驱动默认；布尔值显式强制。仅 NPU |
| `npu-fold` | `null` | `null` / `true` / `false`。NPUW 层折叠：`null` 在 NPU 3720 自动设为 `NPUW_FOLD=NO`（每 decode 步约 40–70ms，首次编译约 3 分钟、编译产物缓存在模型目录 `npu_cache/`，热加载约 7s），其它架构沿用驱动默认；布尔值显式强制（`true` 折叠、`false` 展开）。仅 NPU |
| `device-id` | `0` | 保留的设备编号字段 |
| `max-num-seqs` | `1` | `1..64`，该模型同时生成的最大请求数（执行槽位） |
| `max-queue` | `0` | `0..4096`，**等待中**请求上限；`0` 表示不限。满时返回 429 `queue_full` |
| `queue-timeout-ms` | `30000` | `0..86400000`，等待槽位的最长时间；`0` 表示无限。超时返回 503 `queue_timeout` |

## `server`

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | 监听地址 |
| `port` | `8080` | `1..65535` |
| `api-keys` | `[]` | 非空时启用鉴权：接受 `Authorization: Bearer <key>` 或 `x-api-key: <key>`；`/health` 不需要 key |
| `cors-origins` | `[]` | 非空时允许这些跨域来源，允许所有方法和请求头 |

## 准入与生命周期

- 每个模型独立一个 `ModelGate`。同优先级先到先得；正在执行的请求由 `max-num-seqs` 限流，不占等待名额。
- 队列满、超时分别映射 429 / 503；暂停时新请求得到 503 `model_paused`，已等待请求保持等待直到恢复或超时。
- `pause` 停止准入但不释放权重；`unload` 只关闭空闲模型；`sleep` 只接受空闲模型并关闭权重，记住休眠状态，此时 `load` 返回 503；`wake` 清除休眠/暂停，之后的请求或显式 `load` 会重新加载。

## 校验失败

JSON 格式错误、`version` 不符、未知字段、别名重复或取值越界都会使 `doctor` 非零退出、`serve` 拒绝启动。配置层没有采样参数；采样是逐请求参数，范围见 [接口文档](api.md)。
