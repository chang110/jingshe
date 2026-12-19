# Architecture

```
HTTP client (OpenAI SDK / curl)
        │
        ▼
server/app.py ── FastAPI routes, OpenAI payload encoding, SSE, auth
        │  depends only on the engine contract types
        ▼
engine/registry.py ── Engine: alias → model, lazy load + thread safety + error cache + health
        │
        ▼
engine/base.py ── Backend / LoadedModel contracts, GenerationParams, error hierarchy
        │
   ┌────┴─────┐
   ▼          ▼
openvino.py  mock.py ── each binds the contract to a concrete runtime
   │
   ▼ (planned)
native/ ── C++ kernel: device memory, KV cache, sampler
```

The rule: **upper layers know the contract, never the runtime.** `server` does not know OpenVINO exists; `engine` does not know HTTP exists. Adding an NPU vendor means adding one `Backend` implementation — no route or config-shape changes.

On the C++ side, [backend.h](../../native/include/jingshe/backend.h) mirrors the same contract (`ModelSpec` / `GenerationParams` / `Model::generate` / `Backend::load`), field for field. Change one side and change the other, or the two drift apart when the native binding lands.

## Module responsibilities

### config.py

`load_config(path)` reads JSON and validates it into `ServiceConfig` with pydantic. Three models: `ServiceConfig` (version / models / server / log-level), `ServerConfig` (host / port / api-keys), `ModelConfig` (one model's path, alias, backend, device, precision, context length).

`ModelConfig.name` is the public alias: explicit `alias` wins, otherwise `Path(model).stem`. Fields accept both snake_case and the kebab-case used in config (`max-context`, `device-id`, `api-keys`, `log-level`) via `populate_by_name`.

The field set is closed (`extra="forbid"`), so a typo fails at startup instead of being silently ignored — config mistakes should surface before traffic, not during a request.

### engine/base.py

The contract itself:

- `Backend.available() -> (bool, str)`: whether the runtime is usable, with a reason when not (missing library, driver, or device). Used by `doctor` and `/health`; **never loads weights**.
- `Backend.load(config) -> LoadedModel`: compile/load weights for the configured device.
- `LoadedModel.generate(prompt, params) -> str`, `LoadedModel.stream(prompt, params) -> Iterator[str]`, `LoadedModel.chat(messages, params) -> str`, `LoadedModel.close()`.
- `chat()` has a default implementation that joins messages as `role: content` lines. Backends with a chat template should override it.
- Errors: `JingsheError` (base), `ModelNotFoundError` (unknown alias), `ModelLoadError` (weights or runtime unusable). The HTTP layer maps types to status codes, so adding an error type means deciding its code.

`GenerationParams` holds runtime-agnostic sampling fields (`max_tokens` / `temperature` / `top_p` / `stop` / `extra`). Runtime-specific knobs go in `extra` — don't widen the shared fields.

### engine/registry.py

`Engine` owns config, backend instances, loaded models, and load errors. It is the only place allowed to manage a `LoadedModel` lifecycle.

- `get(alias)`: cache hit returns immediately; error-cache hit raises `ModelLoadError`; otherwise it loads under a lock and caches the result. **A failed load is remembered** and not retried in this process — otherwise every request would retry a compile that is bound to fail. Restart to retry.
- `health()`: returns per-model status strings and **does not load**, so `/health` is safe to poll.
- The constructor rejects duplicate aliases with `ValueError`.

### engine/native.py

`NativeBackend` wraps the pybind11 module `jingshe_kernel` (see [backends.md](backends.md), native kernel status): `available()` / `load()` forward to the C++ `Backend`; `NativeModel.stream()` runs C++ `generate()` on a thread, the token callback writes into a `queue.Queue`, and the Python generator yields from that queue. Exceptions in the C++ thread are captured and re-raised as `ModelLoadError` on the consumer side. When the module has not been built, `available()` returns `(False, "jingshe_kernel module not built ...")` and `load()` raises `ModelLoadError`.

### engine/openvino.py

`available()` imports `openvino`, builds `ov.Core()`, lists devices. `load()` checks the path exists, then calls `compile_model` with the `PRECISION` property derived from `precision`. Any underlying exception is wrapped in `ModelLoadError` carrying the device name.

`generate()` currently raises `ModelLoadError` pointing at the mock or native backend: autoregressive generation lives only in the native kernel (see [backends.md](backends.md)).

### engine/mock.py

Deterministic output for environments without an NPU: running the service locally, writing tests, validating config. `chat()` takes the last user message and returns `[mock:<alias>] echo: <content>`; `stream()` yields 8-character slices to exercise SSE chunking.

### server/app.py

`create_app(config, engine=None)` builds the app and hangs the engine on `app.state`, so tests can inject one. Routes: `/health` (no auth), `/v1/models`, `/v1/chat/completions` (the latter two behind the auth dependency).

The `authorize` dependency is inert while `server.api-keys` is empty — no auth by default for local development.

Streaming is driven by the `_stream()` generator: each backend piece becomes one `chat.completion.chunk`, followed by an empty delta with `finish_reason: "stop"`, then `data: [DONE]`. If a backend raises `JingsheError` mid-stream, an error chunk is emitted before the terminator — the status code is already 200 by then, so the error can only travel inside the stream.

## Request path

For a non-streaming `POST /v1/chat/completions`:

1. pydantic parses the body; unknown fields are ignored (clients may send extra parameters).
2. `engine.get(model)` resolves the alias. Unconfigured → `ModelNotFoundError` → HTTP 404; load failure → `ModelLoadError` → HTTP 503.
3. The body becomes `ChatMessage` objects plus `GenerationParams` (`max_tokens` defaults to 256).
4. `model.chat(messages, params)` returns text.
5. The OpenAI payload is assembled and returned; `usage` is still a placeholder.

Streaming follows the same path, replacing step 4 with `model.stream()` and encoding each piece.

## Concurrency and errors

- **Serial loads, concurrent inference**: loading happens inside the `Engine` lock so two requests never compile the same model twice; calls on loaded models are not locked, so a backend must be thread-safe itself (an OpenVINO `CompiledModel` supports concurrent inference, but a backend holding mutable state must lock it).
- **Two error shapes**: `ModelNotFoundError` / `ModelLoadError` are caught in the route and mapped to 404 / 503 with `detail`; other `JingsheError` reach the global handler and return 500 with `{"error": {...}}`. FastAPI `HTTPException` keeps the framework's `{"detail": ...}`.
- **Process level**: `Engine.close()` releases every loaded model; uvicorn shutdown does not call it yet, so long-running services should clean up explicitly.

## Known limits

- `usage.prompt_tokens` is always 0 and `completion_tokens` approximates whitespace splitting — there is no tokenizer.
- `finish_reason` is always `stop`; a mock `max_tokens` truncation does not report `length`.
- No request queueing, batching, or metrics; one slow request occupies one uvicorn worker thread.
- Only `/v1/chat/completions` exists — no embeddings, completions, or Anthropic compatibility layer.
