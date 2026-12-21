# HTTP API

All endpoints live in one process. When `api-keys` is configured, every route except `GET /health` requires `Authorization: Bearer <key>` or `x-api-key: <key>`. Invalid bodies return 400 (not 422).

## Routes

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Per-model loaded/asleep/failed health without loading weights (no auth) |
| `GET /v1/models` | `{object:"list", data:[{id, object:"model", created, owned_by:"jingshe"}]}` |
| `POST /v1/chat/completions` | OpenAI Chat Completions, including SSE |
| `POST /v1/completions` | OpenAI text completion, SSE, `echo`, `logprobs` |
| `POST /v1/messages`, `/messages` | Anthropic Messages, including SSE |
| `POST /v1/messages/count_tokens`, `/messages/count_tokens` | Tokenize the rendered system/messages/tools/thinking prompt → `{input_tokens}` |
| `POST /tokenize`, `/v1/tokenize` | `{model,text}` → `{tokens:[int]}` |
| `POST /detokenize`, `/v1/detokenize` | `{model,tokens:[int]}` → `{content}`; 400 without a tokenizer |
| `GET /slots` | Per-model slots, waiting queue and admission/timeout/rejection counters |
| `GET /stats/live` | `{now, slots, recent}`; `recent` holds samples of recently finished requests (`?window=` caps the count, 1–1000, default 600) for the live throughput charts |
| `GET /status`, `/v1/status` | `{object:"status", health, slots}` |
| `GET /metrics` | JSON by default; `?format=prometheus` or `Accept: text/plain` selects Prometheus text |

## Messages and templates

Chat messages accept `system`, `developer` (normalized to `system`), `user`, `assistant`, and `tool`. `content` may be a string or `[{"type":"text","text":"..."}]`; images and other parts return 400. Assistant messages may carry `reasoning_content` and `tool_calls`; tool messages may carry `tool_call_id` and `name`. An empty list or unknown role is a request error.

- When the model supplies a `chat_template` (from `tokenizer_config.json`), jingshe renders it with a sandboxed Jinja2 environment exposing `messages`, `tools`, `enable_thinking`, `add_generation_prompt`, and `raise_exception`. Render failures return 400.
- Without a template, a backend-neutral ChatML fallback is used. It is not a guess at another model family's control tokens; configure a model whose tokenizer understands ChatML when using it.
- Function tools are supported with omitted/`auto`/`none` choice. Forced tool selection returns 400. Unsupported optional fields such as `parallel_tool_calls` are ignored.
- Thinking is enabled only for a model whose template mentions `enable_thinking`; `enable_thinking`, `chat_template_kwargs.enable_thinking`, or a `reasoning_effort` other than `none` can request it. Reasoning is separated into `reasoning_content` (OpenAI) or a `thinking` block (Anthropic), never mixed into normal text.
- Output is parsed incrementally: client stop sequences (up to four non-empty strings) are matched across token boundaries and removed; `<think>…</think>` is split into reasoning; `<tool_call>{"name":...,"arguments":...}</tool_call>` becomes a function call (fragmented input works; object arguments are serialized as JSON). Malformed tool JSON stays ordinary text. A matched stop cancels and drains the underlying stream.

## Sampling

All generation APIs share these fields (default → range/meaning):

| Field | Default → range / meaning |
| --- | --- |
| `max_tokens` | Defaults to 1024 for Chat, Completions and Messages; `1..1000000`. Chat's `max_completion_tokens` takes precedence. Remaining context still bounds it, and exhausting it reports `finish_reason="length"` (the console flags the truncation under the bubble) |
| `temperature` | `0.7`, `0..5`; `0` is greedy and still applies bias and penalties |
| `top_p` | `1.0`, `0..1`; `0` or `1` disables nucleus truncation |
| `top_k` | `0` off, `0..1000000`; `0` keeps every finite logit |
| `min_p` | `0`, `0..1`; relative to the largest surviving probability |
| `repetition_penalty`, `presence_penalty`, `frequency_penalty` | `1.0`, `0`, `0`; repetition `(0,10]`, presence/frequency `[-2,2]` |
| `penalty_last_n` | `64`, `-1..1000000`; history window including prompt and generated tokens, `-1` disables penalties |
| `seed` | unset; `0..2^64-1`, Philox sampling seed; random per request when omitted |
| `logit_bias` | `null`; `{"<token_id>": bias}`, non-negative integer ids and bias `[-100,100]`, added to raw logits |
| `logprobs`, `top_logprobs` | `false`, `0`; logprobs is bool or integer `0..20`; top count `0..20` and requires logprobs |
| `tfs`, `typical` | `0`, `0..1`; tail-free / locally typical sampling (advanced) |
| `top_a` | `0`, `0..1`; cut below `top_a * p_max²` (advanced) |
| `xtc_probability`, `xtc_threshold` | `0`, `0.1`; probability `0..1`, threshold `0..0.5` (advanced) |
| `dynatemp_min`, `dynatemp_max`, `dynatemp_exponent` | `0`, `0`, `1`; min/max `0..5`, exponent `0..10`; temperature from normalized entropy (advanced) |
| `smoothing_factor`, `smoothing_curve` | `0`, `1`; factor `0..10`, curve `0..2`; logit smoothing after temperature (advanced) |
| `stop` | String or list; Messages also has `stop_sequences`; at most four total |

**Advanced rule:** if any of `top_a`, `tfs`, `typical`, XTC, dynatemp, or smoothing is enabled, `top_k` must be in `1..64`. A positive `dynatemp_min` requires positive `dynatemp_max >= dynatemp_min`.

The native chain follows basalt's host sampler: raw head logits → logit bias → penalties when history exists → greedy exit for temperature ≤0 → top-k ordering → top-a → TFS → typical → top-p → min-p → dynamic temperature/temperature → smoothing → XTC → categorical draw. Top-p and min-p do not affect greedy selection. XTC and the final pick use distinct Philox purpose tags. `logprobs` always describes the **untouched raw head logits** (natural log-softmax including filtered tokens), so sampling parameters do not change it.

Limits: `n` must be 1; `best_of` must be omitted or 1; `suffix` is unsupported; Chat `response_format` accepts text/default only; Anthropic supports text/tool_use blocks and thinking output, while `budget_tokens` is accepted metadata and does not impose a separate limit.

## Non-streaming responses

- **OpenAI Chat:** `choices[0]` has `index:0`, `message:{role:"assistant", content, ...}`, and `finish_reason` (`stop`, `length`, or `tool_calls`). Optional message fields are `reasoning_content` and `tool_calls:[{id,type:"function",function:{name,arguments}}]`. With logprobs, `choices[0].logprobs.content` is `[{token,bytes,logprob,top_logprobs:[{token,bytes,logprob}]}]`. The envelope also has `usage`, `timings`, `id`, `created`, and `model`.
- **OpenAI Completions:** `choices[0]` is `{text,index,finish_reason,logprobs}`. `echo:true` prepends the prompt. Logprobs contain `tokens`, `token_logprobs`, `top_logprobs`, and `text_offset`; it is null when not requested.
- **Anthropic Messages:** `{id:"msg_…",type:"message",role:"assistant",model,content:[...],stop_reason,stop_sequence,usage}`. Blocks are `thinking:{type,thinking,signature}`, `text:{type,text}`, or `tool_use:{type,id,name,input}`. `stop_reason` is `end_turn`, `max_tokens`, `stop_sequence`, or `tool_use`.

`timings` reports prompt/decode token counts, prefill/decode milliseconds, prefill/decode rates, and time to first token. Usage uses tokenizer/kernel counts (`native`, `mock`); OpenAI adds `prompt_tokens_details.cached_tokens` and `completion_tokens_details.reasoning_tokens` (normally zero cached tokens; reasoning tokens count text events carrying reasoning). Anthropic maps these to `input_tokens` / `output_tokens` and optional `cache_read_input_tokens`.

## SSE streaming

- Chat emits an initial assistant role delta, content/reasoning deltas, or one tool-call delta with complete name and arguments; then a finish chunk, optional usage-only chunk with empty choices when `stream_options.include_usage` is true, and `data: [DONE]`.
- Completions emits text-completion chunk objects per fragment with the same finish/usage/`[DONE]` convention.
- Messages emits `message_start`, `content_block_start`, `content_block_delta` (`text_delta`, `thinking_delta`, or `input_json_delta`), `content_block_stop`, `message_delta` with stop reason and output tokens, then `message_stop`.
- Errors after headers become SSE error frames. Client disconnect releases the slot and records cancellation; native generation stops cooperatively when it observes the cancel signal.

## Lifecycle controls

Body fields (optional): `model` (omit for every model), and `unload` (pause only).

| Path | Success response and effect |
| --- | --- |
| `POST /pause` | `{status:"paused",model,paused,unloaded}`; `unload:true` pauses then unloads idle models and resumes admission if unloading fails |
| `POST /wake` | `{status:"awake",model,woken,paused}`; clears asleep and paused state without eagerly loading |
| `POST /sleep` | `{status:"asleep",model,models}`; closes idle loaded models and marks them asleep; 409 if busy, 503 if not loaded |
| `POST /load`, `/v1/load`, `/models/load` | `{status:"loaded",model}`; model required; asleep returns 503 until woken |
| `POST /unload`, `/v1/unload`, `/models/unload` | `{status:"unloaded",model,models}`; busy returns 409 |

## Errors

OpenAI paths return `{"error":{"message","type","param":null,"code"}}`; Anthropic paths return `{"type":"error","error":{"type","message"}}`.

| Status | Type / code | Cause |
| --- | --- | --- |
| 400 | `invalid_request_error`, optionally `context_length_exceeded` | Invalid body, template/tool error, context exceeded, tokenizer unavailable |
| 401 | `invalid_request_error` | Missing or invalid API key |
| 404 | `not_found_error`, `model_not_found` | Unconfigured model |
| 409 | `model_busy` | Closing a model with active or waiting requests |
| 429 | `rate_limit_error`, `queue_full` | `max-queue` waiting requests reached (`Retry-After: 1`) |
| 503 | `model_paused`, `queue_timeout`, or server error | Paused/asleep model, queue timeout, load failure (`Retry-After` on 429/503) |
| 500 | `server_error` | Native inference or internal failure |
| 499 | internal `cancelled` only | Client disconnect/cancellation; not normally sent as an HTTP response |

## Metrics

JSON `/metrics` returns `{counters,histograms,gauges,health,uptime_seconds}`; text mode exposes counter samples, histogram buckets/sums/counts, and typed gauges. Counters: `jingshe_requests_finished_total{model_name,finished_reason}`, `jingshe_prompt_tokens_total`, `jingshe_generation_tokens_total`, `jingshe_reasoning_tokens_total`, `jingshe_request_errors_total{error_type}`. Histograms (seconds or tokens/s): `jingshe_request_queue_time_seconds`, `jingshe_request_duration_seconds`, `jingshe_time_to_first_token_seconds`, `jingshe_time_per_output_token_seconds`, `jingshe_prefill_seconds`, `jingshe_decode_seconds`, `jingshe_prefill_tokens_per_second`, `jingshe_decode_tokens_per_second`. Gauges: `jingshe_requests_running`, `jingshe_requests_waiting`, `jingshe_request_slots`, `jingshe_model_state{model_name,state}`, `jingshe_max_context_tokens{model_name}`. Counters live in process memory and reset on restart.
