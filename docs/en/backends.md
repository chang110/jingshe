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
- `generate()` / `stream()`: **not implemented**; they raise `ModelLoadError` pointing at `backend=mock`. Autoregressive generation (KV cache, sampling, stop sequences) currently lives only in the native kernel's `native` backend (below).

Dependency: `uv pip install -e ".[openvino]"` (installs `openvino>=2024.4`). Intel NPU also needs its plugin and driver; `doctor` reports "library missing" and "device missing" separately.

## Mock backend

[engine/mock.py](../../src/jingshe/engine/mock.py). Deterministic output, no device needed: for running the service where there is no NPU, writing tests, and validating config.

- `chat()` takes the last message and returns `[mock:<alias>] echo: <content>`.
- `generate()` truncates to `max_tokens` characters (an approximation, not tokens).
- `stream()` yields 8-character slices to exercise SSE chunking.

`max-context` is recorded but unused in the mock.

## Model package requirements

The `native` backend expects an OpenVINO export directory containing at least:

- `openvino_model.xml` + `openvino_model.bin`: a stateful KV-cache autoregressive LLM IR with `input_ids` / `attention_mask` / `position_ids` (i64) and optionally a fourth `beam_idx` (i32) input.
- `openvino_tokenizer.xml` + `.bin` and `openvino_detokenizer.xml` + `.bin`: tokenizer / detokenizer IRs compiled on CPU. The tokenizer IR uses extension ops from `openvino_tokenizers`; `native.py` registers the extension library via the `OPENVINO_TOKENIZERS_PATH_GENAI` convention.

The Python `openvino` backend accepts anything `core.compile_model` takes directly (OpenVINO IR directory or `.onnx`), but it cannot generate.

Still missing for decoder-only LLMs:

1. Chat template — `chat()` currently just joins messages as `role: content`; `usage` is still a whitespace-word approximation, not real token counts.
2. Weight packaging convention — following basalt's `.basalt` pack idea: one directory holding IR, tokenizer, and config, so users do not assemble paths by hand.

## Adding a backend

1. Create `src/jingshe/engine/<vendor>.py` implementing `Backend` and `LoadedModel`.
2. Register the name in the `_BACKENDS` dict in [engine/registry.py](../../src/jingshe/engine/registry.py).
3. Add the name to the `ModelConfig.backend` enum in [config.py](../../src/jingshe/config.py), otherwise config validation rejects it.
4. For native acceleration, add the implementation under `native/src/` and gate it with a CMake option, following the `JINGSHE_WITH_OPENVINO` pattern.
5. Add tests: at minimum both `available()` outcomes, the `load()` failure path, and the API-level 404/503 mapping.

## Native kernel status

- `src/mock_backend.cpp`: mock kernel backend, built by default.
- `src/openvino_backend.cpp`: OpenVINO generation kernel, built only with `-DJINGSHE_WITH_OPENVINO=ON` and a successful `find_package(OpenVINO)`; otherwise CMake prints one line and skips it.
- `src/bindings.cpp`: pybind11 bindings; with `-DJINGSHE_WITH_PYTHON=ON` it produces the `jingshe_kernel` extension module (under `native/build/py/Release/`), loaded by `NativeBackend` in [engine/native.py](../../src/jingshe/engine/native.py). Generation runs in a GIL-free C++ loop; tokens return to Python through a queue via callback and are yielded from `stream()`.
- Decode loop: each request creates its own `InferRequest` with an independent KV cache; the first step feeds the full prompt, later steps feed one new token plus its absolute position; temperature / top-p sampling and stop sequences are handled in C++.
- **NPU path**: the dynamic `(?,?)` IR cannot be compiled directly (`Upper bounds are not specified`). When the device name contains `NPU`, the kernel follows `openvino.genai` and sets `NPU_USE_NPUW=YES`, `NPUW_LLM=YES`, `NPUW_LLM_BATCH_DIM`, `NPUW_LLM_SEQ_LEN_DIM`, `NPUW_LLM_MAX_PROMPT_LEN=1024`, `NPUW_LLM_MIN_RESPONSE_LEN=128`, deriving the batch / seq axes from the rank-4 `ReadValue` initial state shape (on the local model `[?,8,0,128]` → batch=0, seq=2). The NPUW generate stage requires `attention_mask` to cover all stored KV plus the current token, so on NPU every step passes an all-ones mask of cumulative length; CPU keeps passing only the current step's `seq_len` entries.
- Known limits: each output token is one synchronous `infer()`, about 6 seconds per token on the local NPU; sampling decodes each token and matches stop sequences on the text; `finish_reason` is always `"stop"`.
