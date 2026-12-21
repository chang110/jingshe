# Web console

After `jingshe serve`, open <http://127.0.0.1:8080/ui/> in a browser (the root path `/` redirects to `/ui/`).

The console ships as static files inside the package (`src/jingshe/server/static/`): no build step, no CDN, so it also works offline.

## Authentication

The **API Key** field in the top bar is stored in browser `localStorage` (key `jingshe.apikey`) and sent as `Authorization: Bearer <key>` on every request. Leaving it empty means no authentication, matching an empty `server.api-keys` in the config.

`/params` and `/config` use the same authentication, and `/config` replaces `api-keys` with `["***"]` so real keys never reach the browser.

## Pages

| Page | Contents | Source |
| --- | --- | --- |
| Console | Decode / prefill / cache metrics, then request, stats and slots panes, with a status bar for the queue and totals | `/health`, `/metrics?format=json`, `/slots`, `/stats/live` |
| Chat | Talk to any endpoint with live parameter tuning | `/v1/chat/completions`, `/v1/completions`, `/v1/messages` |
| Models | Full parameters and lifecycle actions per model, scheduling state, server config | `/config`, `/health`, `/slots`, `/load`, `/unload`, `/sleep`, `/wake`, `/pause` |
| Tools | Tokenize / detokenize, token counting, raw request sender | `/tokenize`, `/detokenize`, `/v1/messages/count_tokens` |
| Parameters | Catalog of every request parameter and config field, searchable | `/params` |

The model picker on the left of the top bar is the active model and stays in sync with the chat page. The console and models pages refresh every 3 seconds (the models page has an auto-refresh toggle); live metrics refresh every second.

### Console

Three metric panels along the top:

- **Decode** and **Prefill**: speed curves (tok/s) over the last 180 seconds. While a request is generating the label reads **Live** and the value comes from the per-token rate of the active slot; when idle they fall back to the most recent request, labelled **Last request**, together with prompt length, total time and cache hit rate. The series live in process memory and are cleared on restart.
- **Cache**: prompt-cache hit rate of the most recent request. The grid below shows one cell per recent request (up to 60); brighter means a higher hit rate.

Below them, three panes:

- **Requests**: recently finished requests with time, ID, slot, endpoint, duration, prompt tokens, cache hit rate, TTFT, output tokens and decode rate, newest first.
- **Stats**: cumulative counters, histograms (count / mean / p50 / p95) and the full counter list.
- **Slots**: service state plus per-model slots, waiting queue and admission counters.

The status bar at the bottom always shows the clock, the current queue (`s<slot> tg=<generated> <rate>/t`) and the totals of finished requests, prompt tokens and output tokens.

### Chat

- The endpoint dropdown switches between OpenAI Chat Completions, OpenAI Completions and Anthropic Messages; request bodies and response parsing follow.
- With **Stream** enabled the response is SSE, and the response pane renders content, thinking blocks, tool calls and the final `usage` separately; timings such as prompt/decode speed and time to first token are shown afterwards.
- **Raw JSON** lets you edit and send the request body directly, for edge-case checks that bypass the form.
- The parameter form on the right is generated from the endpoint schema. Advanced groups (adaptive sampling, logprobs, tools, thinking, Anthropic-only) are collapsed by default. With **Changed only** on, just the parameters differing from their defaults are submitted; turning it off submits every visible parameter. **Advanced** reveals all groups.

### Models

One card per configured model listing every `ModelConfig` field (including the optional `npu-*` and `speculative` ones), with load / unload / sleep / wake / pause buttons and a "use in chat" shortcut. Below are the scheduling state (slot usage and waiting queue) and the server configuration (`ServerConfig` + `ServiceConfig`).

### Parameters

The catalog covers every field of the three inference endpoints plus `ModelConfig`, `ServerConfig` and `ServiceConfig`, giving type, default, bounds and description for each. Filter by source, search by name or description.

## Endpoints used

| Endpoint | Description |
| --- | --- |
| `GET /params` | Parameter catalog derived from the pydantic models: groups, field types, defaults, bounds, suggested widget |
| `GET /config` | Effective configuration (`api-keys` redacted), each model carrying its resolved `name` |
| `GET /ui/` | Console static assets |

The catalog is derived from the request schemas at runtime, so every sampling parameter (penalties, top-k / top-a / top-p, min-p, TFS, typical, XTC, dynamic temperature, smoothing, seed, `logit_bias`, logprobs and so on) has a control in the UI without touching the front end when fields are added.

## Current limits

- Chat history lives in memory only; refreshing the page clears it.
- Metrics and slots reflect the current process; there are no historical charts.
- No benchmark, share or concurrency-lock pages like basalt provides.