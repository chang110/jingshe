# Backends

A backend is the runtime adapter: it binds the contract in [engine/base.py](../../src/jingshe/engine/base.py) to a concrete device stack. Adding an NPU vendor means adding one `Backend` implementation — routes and config shape stay untouched.

## Contract

Python side (`engine/base.py`):

```python
class Backend:
    name: str
    def available(self) -> tuple[bool, str]: ...   # (usable, reason); loads no weights
    def load(self, config: ModelConfig) -> LoadedModel: ...

class LoadedModel:
    def generate(self, prompt: str, params: GenerationParams) -> str: ...
    def stream(self, prompt: str, params: GenerationParams) -> Iterator[str]: ...
    def chat(self, messages: list[ChatMessage], params: GenerationParams) -> str: ...  # has a default
    def close(self) -> None: ...                                                        # no-op default
```

The C++ side, [native/include/jingshe/backend.h](../../native/include/jingshe/backend.h), mirrors the same contract: `ModelSpec` / `GenerationParams` / `Model::generate(prompt, params, on_token)` / `Backend::available/load`. `Model::generate` returns `false` when the callback asked to stop. **Change one side, change the other.**

Conventions:

- `available()` must be cheap — `/health` and `doctor` call it, so it must not load weights.
- `load()` failures always raise `ModelLoadError`, with the model name and device in the message so it can be shown to users verbatim.
- `stream()` may be implemented on top of `generate()` (slice and yield), but a genuinely streaming backend should chunk on its own.
- Loaded models are called concurrently, so a `LoadedModel` implementation must be thread-safe.

## OpenVINO backend

[engine/openvino.py](../../src/jingshe/engine/openvino.py)

- `available()`: import `openvino` → build `ov.Core()` → list `available_devices`. Missing library returns `(False, "openvino is not installed: ...")`; library present but no device returns `(False, "no OpenVINO device")`.
- `load()`: checks the `model` path exists first (else `path not found`), then calls `core.compile_model(path, device, {"PRECISION": ...})`. `precision` maps to OpenVINO's `FP16` / `FP32` / `INT8` / `INT4`. Underlying exceptions are wrapped in `ModelLoadError`, e.g. `model 'x': compile failed on NPU: <reason>`.
- `generate()` / `stream()`: **not implemented**; they raise `ModelLoadError` pointing at `backend=mock`. Autoregressive generation needs a KV cache, a sampler, and stop-sequence handling — either a decode loop in Python or the native kernel (below).

Dependency: `uv pip install -e ".[openvino]"` (installs `openvino>=2024.4`). Intel NPU also needs its plugin and driver; `doctor` reports "library missing" and "device missing" separately.

## Mock backend

[engine/mock.py](../../src/jingshe/engine/mock.py). Deterministic output, no device needed: for running the service where there is no NPU, writing tests, and validating config.

- `chat()` takes the last message and returns `[mock:<alias>] echo: <content>`.
- `generate()` truncates to `max_tokens` characters (an approximation, not tokens).
- `stream()` yields 8-character slices to exercise SSE chunking.

`max-context` is recorded but unused in the mock.

## Model package requirements

The OpenVINO backend currently accepts anything `core.compile_model` takes directly: an OpenVINO IR directory (`.xml` + `.bin`) or `.onnx`.

For decoder-only LLMs, more is still needed (not implemented):

1. Tokenizer and chat template — they decide how `chat()` assembles the prompt and how `usage` counts tokens.
2. Decode loop — KV cache management, sampling (temperature / top_p), stop-sequence matching, `max_tokens` truncation reporting `finish_reason: "length"`.
3. Weight packaging convention — following basalt's `.basalt` pack idea: one directory holding IR, tokenizer, and config, so users do not assemble paths by hand.

## Adding a backend

1. Create `src/jingshe/engine/<vendor>.py` implementing `Backend` and `LoadedModel`.
2. Register the name in the `_BACKENDS` dict in [engine/registry.py](../../src/jingshe/engine/registry.py).
3. Add the name to the `ModelConfig.backend` enum in [config.py](../../src/jingshe/config.py), otherwise config validation rejects it.
4. For native acceleration, add the implementation under `native/src/` and gate it with a CMake option, following the `JINGSHE_WITH_OPENVINO` pattern.
5. Add tests: at minimum both `available()` outcomes, the `load()` failure path, and the API-level 404/503 mapping.

## Native kernel status

`native/` is a skeleton today:

- `src/mock_backend.cpp` is implemented and built by default, producing the static library `libjingshe_kernel.a`.
- `src/openvino_backend.cpp` is a draft and **has not been compiled** (no OpenVINO on this machine). It only joins the build with `-DJINGSHE_WITH_OPENVINO=ON` and a successful `find_package(OpenVINO)`; otherwise CMake prints one line and skips it.
- There is no binding between the Python and C++ layers yet (no pybind11 / ctypes path). When that lands, decide who owns the `CompiledModel` lifetime, how errors cross the language boundary, and how streaming callbacks map onto Python generators.