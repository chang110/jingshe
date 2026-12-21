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
| Chat | Right-hand drawer for talking to any endpoint, with a params panel on demand | `/v1/chat/completions`, `/v1/completions`, `/v1/messages` |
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

Chat is a drawer that slides in from the right over the current page: the **Chat** nav item opens it, clicking it again closes it, and Esc closes it too. While closed the drawer is `inert`, though a stream already in flight keeps running. The drawer is at most 880px wide and goes full width on narrow windows.

- The endpoint dropdown switches between OpenAI Chat Completions, OpenAI Completions and Anthropic Messages; request bodies and response parsing follow.
- The transcript fills the middle of the drawer with a centred hint when empty. Messages are told apart by alignment, like a chat app: yours sit right, model replies left, and a small line under each reply gives `N tok · X tok/s · TTFT Y ms` for that request (streaming adds `stream_options.include_usage` so the token count and rate are known); when `max_tokens` truncates the reply, that line appends an accented "hit the max_tokens limit, output truncated". Thinking blocks fold inside the bubble; a non-streaming response folds into a "Response JSON" disclosure below it.
- The composer and its **Send** button stay pinned at the bottom; the row beneath holds the system prompt, the role and **Stream**, with the previous request's timings (tokens, decode speed, TTFT) on the right. **Stream** is on by default and renders content, thinking blocks, tool calls and the final `usage` over SSE as they arrive.
- **Raw JSON** lets you edit and send the request body directly, for edge-case checks that bypass the form.
- The parameter form is hidden by default; the **Params** button in the chat header slides it out (badged with the number of changed parameters), and clicking outside it or pressing Esc puts it away — Esc closes the panel first, then the drawer on the next press. It is generated from the endpoint schema, with advanced groups (adaptive sampling, logprobs, tools, thinking, Anthropic-only) collapsed. With **Changed only** on, just the parameters differing from their defaults are submitted; turning it off submits every visible parameter. **Advanced** reveals all groups.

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