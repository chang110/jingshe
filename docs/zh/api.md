# 接口

实现在 [server/app.py](../../src/jingshe/server/app.py)，请求体在 [server/schemas.py](../../src/jingshe/server/schemas.py)。目标是对齐 OpenAI Chat Completions 的报文形状，让现成客户端能直接连。

OpenAPI JSON 在 `/openapi.json`，Swagger UI 在 `/docs`。

## 鉴权

`server.api-keys` 为空数组时不鉴权（本地开发默认）。非空时，`/v1/*` 要求请求头 `Authorization: Bearer <key>`，key 必须精确匹配列表中某一项，否则返回 401。`/health` 始终不需要鉴权，方便探针调用。

## GET /health

不加载权重，可频繁调用。

```json
{ "loaded": false, "models": { "qwen3": "ready" } }
```

- `loaded`：只要有任何模型已加载就是 `true`；配置里一个模型都没有时也是 `true`（没有可加载的东西）。它**不**表示"所有模型都就绪"。
- `models.<别名>` 取值：

| 值 | 含义 |
| --- | --- |
| `loaded` | 权重已在设备上 |
| `ready` | 未加载，但后端报告设备可用 |
| `error: <原因>` | 之前加载失败过，错误被缓存，本进程内不会重试 |
| `unavailable: <原因>` | 后端报告不可用（缺库、无设备等） |

## GET /v1/models

```json
{
  "object": "list",
  "data": [ { "id": "qwen3", "object": "model", "created": 1797691410, "owned_by": "jingshe" } ]
}
```

`id` 即配置里的别名，也就是聊天请求里要填的 `model`。

## POST /v1/chat/completions

请求字段（未列出的字段被忽略，方便客户端多带参数）：

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `model` | string | 必填 | 模型别名 |
| `messages` | array | 必填 | `{role, content}` 列表；`role` 缺失按 `user` 处理 |
| `max_tokens` | int \| null | `256` | 上限 1；`null` 走默认 |
| `temperature` | float | `0.7` | 透传给后端 |
| `top_p` | float | `1.0` | 透传给后端 |
| `stop` | string \| array \| null | `null` | 停止序列，两种写法都接受 |
| `stream` | bool | `false` | 是否走 SSE |

### 非流式响应

```json
{
  "id": "chatcmpl-3f9c1a...",
  "object": "chat.completion",
  "created": 1797691410,
  "model": "qwen3",
  "choices": [ { "index": 0, "message": { "role": "assistant", "content": "..." }, "finish_reason": "stop" } ],
  "usage": { "prompt_tokens": 0, "completion_tokens": 12, "total_tokens": 12 }
}
```

`usage` 是占位值：`prompt_tokens` 恒为 0，`completion_tokens` 用空白分词近似。没有 tokenizer 之前不要拿它做计费或限流。

### 流式响应

`stream: true` 时返回 `text/event-stream`，每个片段一行：

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":1797691410,"model":"qwen3","choices":[{"index":0,"delta":{"content":"你"},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

后端在流中途出错时，先补一个 `{"error":{"message":...,"type":"server_error"}}` 数据行再收尾——此时状态码已经是 200，错误只能从流里读。

## 错误码

| 状态码 | 触发条件 | 响应体 |
| --- | --- | --- |
| 401 | 配了 `api-keys` 且 token 缺失或不匹配 | `{"detail":"invalid api key"}` |
| 404 | `model` 别名不在配置里 | `{"detail":"unknown model 'nope'; configured: qwen3"}` |
| 422 | 请求体不合 schema（缺 `model`、`max_tokens: 0` 等） | FastAPI 默认校验错误 |
| 503 | 模型加载失败（缺 openvino、路径不存在、设备编译失败） | `{"detail":"<具体原因>"}` |
| 500 | 其他 `JingsheError` | `{"error":{"message":"...","type":"server_error"}}` |

注意两种错误体形状不同：路由内主动抛的 `HTTPException` 是 `{"detail": ...}`，全局 handler 兜住的是 `{"error": {...}}`。客户端解析时要兼容。

503 是可重试的语义（比如装好 openvino 后重启就好），404 不是（别名写错了）。但**加载失败会被 `Engine` 缓存**，同一进程内重试同一别名仍会拿到缓存的错误，需要重启进程。

## 示例

```powershell
$body = '{"model":"qwen3","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -H "Authorization: Bearer ***" \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

OpenAI SDK 指向本服务即可：`base_url="http://127.0.0.1:8080/v1"`，`api_key` 填配置里的某个 key。

## 已知限制

- 只有 `/v1/chat/completions`，没有 embeddings、补全接口和 Anthropic 兼容层。
- `finish_reason` 恒为 `stop`；`max_tokens` 截断目前不会报 `length`。
- 没有请求排队、批处理和指标端点。
- 多轮对话的 prompt 拼接是后端默认实现（`role: content` 逐行），没有 chat template。