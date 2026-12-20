# Architecture

## Layering

```
HTTP clients (OpenAI SDK / Anthropic SDK / curl)
        │
        ▼
server/app.py ── routes, SSE, lifecycle controls, error envelopes, auth
        │  server/schemas.py ── pydantic request models
        │  server/generation.py ── validation, template rendering, output assembly, cancellation, instrumentation
        ▼
engine/registry.py ── Engine: alias → model, lazy loading, sleep/pause/unload, health, Prometheus text
        │  engine/runtime.py ── ModelGate admission queues, leases, Metrics
        │  engine/template.py ── model chat_template rendering
        │  engine/parsers.py ── stop sequence matcher, reasoning split, tool call parsing
        ▼
engine/base.py ── Backend / LoadedModel / GenerationStream contracts, GenerationParams, errors
        │
   ┌────┼──────────┐
   ▼    ▼          ▼
 mock.py openvino.py native.py ── bind the contract to a concrete runtime
                         │
                         ▼
 native/ ── C++ kernel: OpenVINO autoregressive loop, KV cache, C++ sampling chain, tokenizer, logprobs
```

The rule is **upper layers know the contract, never the runtime**: routes do not branch on OpenVINO specifics, and backends know nothing about HTTP. Adding an NPU backend means adding one `Backend` implementation and a registry entry without changing API shapes. The C++ header [backend.h](../../native/include/jingshe/backend.h) mirrors the Python contract; see [backends.md](backends.md).

## Module responsibilities

### `config.py`

`load_config(path)` reads JSON and validates a `ServiceConfig`: `version`, `models`, `server`, `log-level`, and `default-priority`. `ModelConfig` holds the model path, alias, backend, device, precision, context limit, `device-id`, concurrency, and queue settings. Unknown fields are rejected (`extra="forbid"`); snake_case and kebab-case aliases are both accepted. See [configuration.md](configuration.md) for every field.

`ModelConfig.name` is the public alias: explicit `alias` wins, otherwise the final path component of `model` (the directory name for a directory, with no extension appended).

### `engine/base.py`

- `Backend.available() -> (bool, str)` loads no weights; `Backend.load(config) -> LoadedModel` compiles a model.
- `LoadedModel` offers text-level `generate` / `stream`, token-level `stream_detailed() -> GenerationStream`, a default `chat()`, `tokenize()` / `detokenize()`, and `close()`. The default `stream_detailed()` adapter wraps text pieces as `TokenEvent`s; native and mock override it to report real token counts, timings, and logprobs.
- `GenerationStream` iterates token events; after exhaustion `stream.result` holds a `GenerationResult` (`ok/cancelled/finish_reason/error`, prompt/completion counts, prefill/decode/TTFT milliseconds, cached tokens).
- `GenerationParams` carries the unified sampling, bias, and stop fields. `TokenEvent` may carry token id, chosen-token logprob, and top candidates. The C++ `GenerationParams` / `TokenEvent` / `GenerationResult` are the native form of the same contract.
- Errors map to HTTP states: `ModelNotFoundError` (404), `ContextLengthError` (400), `ModelBusyError` (409), `QueueFullError` (429), `ModelPausedError`/`QueueTimeoutError`/`ModelLoadError` (503), and `ModelInferenceError` (500). Request-validation failures use `RequestError` in the service layer.

### `engine/registry.py` and `engine/runtime.py`

`Engine` is the only owner of `LoadedModel` lifecycle. It holds one `ModelGate` per alias, lazily loaded models, load errors, the sleeping set, and process-local `Metrics`.

- `get(alias)` returns a cached model; an error-cache hit re-raises `ModelLoadError`. A first load runs under the engine lock so two requests never compile the same model. A `ModelLoadError` is remembered until explicit `unload`. Loading does not wake a sleeping model and admission is not checked here; `ModelGate` enforces admission.
- `pause` marks a gate paused and notifies waiters so new requests get `ModelPausedError` immediately; already running requests are not interrupted. `resume` (HTTP `/wake`) clears it. `sleep` closes idle loaded models and marks them asleep; `wake` clears sleep/pause flags without compiling. `load` refuses an asleep model; `unload` clears the model and its error cache. `unload` or `sleep` with running or waiting requests raises `ModelBusyError`.
- `health()` never loads weights: `loaded`, `asleep`, `error: …`, or the backend's `available()` result as `ready` / `unavailable: …`. Top-level `loaded` says whether any model is resident or there are no models.
- `ModelGate.acquire(ticket)` bounds each model to `max-num-seqs` active requests. Waiters are ordered by priority (higher number first), then FIFO. `max-queue` counts waiters, not active requests; `0` means no bound. `queue-timeout-ms` bounds only queue wait; `0` means wait without a deadline. A `Lease` releases its slot via context manager. Cancellation can remove a waiter or be polled cooperatively during generation.
- `Metrics` keeps labelled counters, latency/rate histograms, and gauges in memory and renders both JSON and Prometheus text.

### `engine/template.py`

The model package's `tokenizer_config.json` supplies `chat_template`, rendered through `ImmutableSandboxedEnvironment`. Template exceptions, asking for thinking on a model without `enable_thinking` in its template, malformed messages, or image/non-text content produce `TemplateError`, mapped to 400. Backends without a template use the built-in ChatML fallback. `normalize_messages` handles `developer → system`, text content parts, assistant `reasoning_content`/`tool_calls`, and tool correlation fields. `render_and_count` encodes the rendered prompt when the model has a tokenizer and returns text plus real token ids; tokenizer unavailability or failure is a preprocessing request error.

### `engine/parsers.py`

`StopMatcher` matches client stops across fragments while withholding a suffix that might complete a stop. `ReasoningSplitter` separates ` thinking`/`</think>` from visible content. `ToolCallParser` recognizes `<tool_call>…</tool_call>` carrying `name` and `arguments`, possibly across token boundaries; malformed JSON is not accepted as a confirmed tool call. The service composes these in `OutputAssembler` to emit OpenAI or Anthropic deltas.

### Backends

- `engine/native.py`: loads the pybind11 `jingshe_kernel`, forwards model load/close/tokenizer, and `_NativeStream` calls C++ `generate_detailed` on a background thread. A thread-safe queue delivers `TokenEvent`s; the return value fills `GenerationResult`. The native callback polls a cancellation flag. Native context or prompt-window overflow becomes `ContextLengthError`; other native failures become `ModelInferenceError`. Metadata (template, EOS) is read from the package. Effective context is the smaller of configured `max-context` and the runtime-reported capacity, while prompts also have to fit the compiled prompt window.
- `engine/openvino.py`: Python OpenVINO device probing and `compile_model`; `generate()` currently reports unsupported, so actual generation uses `native`.
- `engine/mock.py`: deterministic in-process backend needing no device. It has character-level tokenization, detailed streaming with mock logprobs, chunking, and cancellation, used to exercise config, HTTP, queues, and metrics.

## Request path

For `POST /v1/chat/completions`:

1. pydantic validates the outer shape; validation errors are normalized to protocol-shaped 400 responses.
2. `generation.prepare_chat` resolves the alias (404 if unknown), checks load state, validates sampling/stop/tool-choice/thinking rules, and renders messages and tools using the model's tokenizer template. The result carries prompt text, prompt token ids, thinking mode, and normalized `GenerationParams`.
3. The request acquires a lease on the model's `ModelGate`; pause, full queue, and timeout become 503/429/503. Waiting time is recorded.
4. The native backend calls C++ `generate_detailed`: prefill establishes a per-request KV cache, then decoding and sampling run token by token. Each event delivers only the stable UTF-8 suffix plus optional raw logprobs and top candidates.
5. `OutputAssembler` handles stop, reasoning, and tool calls for OpenAI chat/completion or Anthropic blocks. Non-streaming collects once; SSE emits while generating. Client disconnect cancels the lease's stream, drains the backend thread, and records cancellation.
6. Finish causes (`stop` / `length` / `tool_calls`) map to Anthropic's `end_turn` / `max_tokens` / `stop_sequence` / `tool_use`. Usage and timings come from kernel counts and measured phase/wall times. The final `RequestObserver` records latency, tokens, finish or error.

## Concurrency and errors

- **Serial loads, bounded inference concurrency:** the `Engine` lock protects loading, unloading, and metadata. Per-model gates cap active generation at `max-num-seqs`, while different models may run together. The native backend serializes access to shared device/model state itself; KV caches belong to requests.
- **Two protocol envelopes:** OpenAI routes use `{"error":{message,type,param,code}}`; Anthropic routes use `{"type":"error","error":{type,message}}`. Before streaming begins exception handlers select the HTTP status; after headers an error travels in the SSE stream. Cancellation is recorded as an internal metric outcome and does not require an actual HTTP 499 response.
- **Process lifetime:** `Engine.close()` releases loaded models; embedding/test callers can invoke it explicitly. Restart clears metrics, caches, and loaded state. With synchronous device `infer()`, decode/TTFT includes device wait time and must not be reported as pure arithmetic time.

## Known limits

- The Python `openvino` backend only probes and compiles; it does not generate. NPU/CPU generation requires a `native` build and model package.
- OpenAI `n=1` only; tool choice is auto or disabled; Anthropic `budget_tokens` is not a separate length limit.
- Queues are per-process thread gates, not a distributed scheduler; `/metrics` is not persisted.
- Streaming logprobs are per emitted text delta, not guaranteed one chunk per tokenizer token; sampling variants have not yet been numerically compared against basalt on the real NPU.
- No embeddings, batching, automatic retry of failed loads, or cross-process metric aggregation.
