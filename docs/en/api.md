# API

Implemented in [server/app.py](../../src/jingshe/server/app.py), request bodies in [server/schemas.py](../../src/jingshe/server/schemas.py). The goal is to match OpenAI Chat Completions payloads so existing clients connect unchanged.

OpenAPI JSON at `/openapi.json`, Swagger UI at `/docs`.

## Authentication

With `server.api-keys` empty there is no auth (the local-development default). When non-empty, `/v1/*` requires `Authorization: Bearer <key>` and the token must match one entry exactly, otherwise 401. `/health` never requires auth, so probes work out of the box.

## GET /health

Loads no weights; safe to poll.

```json
{ "loaded": false, "models": { "qwen3": "ready" } }
```

- `loaded` is `true` as soon as any model is loaded, and also `true` when no models are configured (there is nothing to load). It does **not** mean "every model is ready".
- `models.<alias>` values:

| Value | Meaning |
| --- | --- |
| `loaded` | Weights are on the device |
| `ready` | Not loaded, but the backend reports the device usable |
| `error: <reason>` | A previous load failed; the error is cached and not retried in this process |
| `unavailable: <reason>` | The backend reports it unusable (missing library, no device, …) |

## GET /v1/models

```json
{
  "object": "list",
  "data": [ { "id": "qwen3", "object": "model", "created": 1797691410, "owned_by": "jingshe" } ]
}
```

`id` is the configured alias, i.e. the value to send as `model` in chat requests.

## POST /v1/chat/completions

Request fields (unlisted fields are ignored, so clients can send extras):

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `model` | string | required | Model alias |
| `messages` | array | required | `{role, content}` list; a missing `role` is treated as `user` |
| `max_tokens` | int \| null | `256` | Minimum 1; `null` uses the default |
| `temperature` | float | `0.7` | Passed to the backend |
| `top_p` | float | `1.0` | Passed to the backend |
| `stop` | string \| array \| null | `null` | Stop sequences, both spellings accepted |
| `stream` | bool | `false` | Use SSE |

### Non-streaming response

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

`usage` is a placeholder: `prompt_tokens` is always 0 and `completion_tokens` approximates whitespace splitting. Do not bill or rate-limit on it until a tokenizer lands.

### Streaming response

With `stream: true` the response is `text/event-stream`, one line per piece:

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":1797691410,"model":"qwen3","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

If the backend fails mid-stream, an `{"error":{"message":...,"type":"server_error"}}` line is emitted before the terminator — the status code is already 200, so the error can only be read from the stream.

## Error codes

| Status | Trigger | Body |
| --- | --- | --- |
| 401 | `api-keys` configured and the token is missing or unmatched | `{"detail":"invalid api key"}` |
| 404 | `model` alias not in the config | `{"detail":"unknown model 'nope'; configured: qwen3"}` |
| 422 | Body fails schema validation (missing `model`, `max_tokens: 0`, …) | FastAPI default validation error |
| 503 | Model load failed (openvino missing, path absent, compile failure) | `{"detail":"<reason>"}` |
| 500 | Any other `JingsheError` | `{"error":{"message":"...","type":"server_error"}}` |

Note the two body shapes: `HTTPException` raised in a route yields `{"detail": ...}`, while the global handler yields `{"error": {...}}`. Clients should tolerate both.

503 is retryable in principle (install openvino and restart), 404 is not (wrong alias). But **load failures are cached by the `Engine`**: retrying the same alias in the same process returns the cached error, so a restart is required.

## Examples

```powershell
$body = '{"model":"qwen3","messages":[{"role":"user","content":"hello"}],"max_tokens":64}'
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -H "Authorization: Bearer ***" \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

The OpenAI SDK works against this service: `base_url="http://127.0.0.1:8080/v1"` and `api_key` set to one of the configured keys.

## Known limits

- Only `/v1/chat/completions`; no embeddings, completions, or Anthropic compatibility layer.
- `finish_reason` is always `stop`; `max_tokens` truncation does not currently report `length`.
- No request queueing, batching, or metrics endpoint.
- Multi-turn prompt assembly uses the backend default (`role: content` per line); there is no chat template.