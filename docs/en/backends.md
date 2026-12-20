# Backends

A backend binds the contract in [engine/base.py](../../src/jingshe/engine/base.py) to a concrete runtime. Adding an NPU vendor normally means one new `Backend` and a registry entry; HTTP routes and config shape stay unchanged.

## Contract

```python
class Backend:
    name: str
    def available(self) -> tuple[bool, str]: ...   # (usable, reason), loads no weights
    def load(self, config: ModelConfig) -> LoadedModel: ...

class LoadedModel:
    tokenizer_capable = False
    def generate(self, prompt: str, params: GenerationParams) -> str: ...
    def stream(self, prompt: str, params: GenerationParams) -> Iterator[str]: ...
    def stream_detailed(self, prompt: str, params: GenerationParams) -> GenerationStream: ...
    def tokenize(self, text: str) -> list[int]: ...
    def detokenize(self, ids: list[int]) -> str: ...
    def chat(self, messages, params) -> str: ...   # default implementation
    def close(self) -> None: ...                    # no-op default
```

`GenerationStream` yields `TokenEvent(text, id, logprob, top_logprobs)`; after exhaustion `stream.result` holds a `GenerationResult`. Text `stream()` consumes the same detailed native path, dropping empty text and yielding only pieces. Only backends with `tokenizer_capable=True` expose a real tokenizer.

The C++ [backend.h](../../native/include/jingshe/backend.h) mirrors this: `ModelSpec`, `GenerationParams`, `TokenEvent`, `GenerationResult`, `Model::generate` / `generate_detailed` / `tokenize` / `detokenize` / `close`, and `Backend::available` / `load`. Returning `false` from a `generate_detailed` callback requests cancellation; its result reports `ok`, `cancelled`, `finish_reason`, error, token counts, and prefill/decode/TTFT milliseconds. The base detailed method adapts legacy text-only `generate()` implementations; native OpenVINO overrides it.

Conventions:

- `available()` is cheap and loads no model; `/health` and `doctor` call it.
- `load()` failures raise `ModelLoadError` (C++ returns null plus error text) containing the model and device.
- One loaded model is shared across requests, so implementations must be thread-safe and isolate per-request state such as KV.
- `close()` should release device resources and the model is not used afterwards. Python `openvino.close()` only drops references, and native `close()` currently sets a flag; deterministic reclamation of device resources still depends on runtime and object lifetime.

## `native` backend (default)

[engine/native.py](../../src/jingshe/engine/native.py) loads the pybind11 extension `jingshe_kernel`. It tries normal import paths first, then appends the checkout's `native/build/py/Release` to `sys.path`. Before importing it adds OpenVINO DLL directories and, when possible, registers `openvino_tokenizers` through the `OPENVINO_TOKENIZERS_PATH_GENAI` convention.

`NativeBackend.load` calls C++ `make_openvino_backend().load(...)`, passing the device, `max-context`, and optional NPU compilation settings into the kernel. It reads sibling `config.json` / `generation_config.json` / `tokenizer_config.json` for `chat_template`, EOS ids, `max_position_embeddings`, and `model_type`. Devices other than NPU use configured `max-context` as their limit. On NPU the actual limit is the total capacity of the compiled static windows, capped by `max-context`; `NativeModel.max_context`, `/metrics` (`jingshe_max_context_tokens`), and admission checks all use that effective value rather than reporting 4096 when the runtime is smaller.

`NativeModel.stream_detailed()` starts a background thread calling C++ `generate_detailed`. For each token the callback reacquires the GIL, builds an event, and puts it on a thread-safe queue consumed by the Python generator. `stream.cancel()` sets a flag; when C++ observes it in the callback it returns false and stops. At the end the result dictionary populates `GenerationResult`; `ok=false` with an `exceeding max context` error becomes `ContextLengthError`, and other native failures become `ModelInferenceError`. `tokenize` / `detokenize` forward to CPU-compiled IR in C++.

### Model package

`model` points to a directory (or XML whose parent is the package) containing at least:

- `openvino_model.xml` + `openvino_model.bin`: a stateful KV autoregressive LLM IR whose inputs in order are `input_ids` / `attention_mask` / `position_ids` (i64), optionally a fourth `beam_idx` (i32); output tensor 0 is per-token vocabulary logits (float).
- `openvino_tokenizer.xml` + `.bin` and `openvino_detokenizer.xml` + `.bin`, both compiled on CPU. Tokenizer takes a string tensor and returns i64 ids; detokenizer takes one sequence of i64 ids and returns a string. Missing either fails loading.
- Recommended: source-model `config.json`, `generation_config.json`, and `tokenizer_config.json` with `chat_template`. Without them defaults are max context 4096, EOS `{151645, 151643}`, no template (ChatML fallback), and no model-advertised thinking toggle.

### Native generation semantics

- Every request reuses the pooled `InferRequest` warmed at load time and calls `reset_state()` to rebuild its own KV. Step one feeds the full tokenized prompt; later steps feed one token and its absolute position. On NPU the all-ones `attention_mask` covers stored KV plus the current token; on other devices it only has the current step's `seq_len` entries.
- The kernel enforces the generation allowance: a prompt above the limit is a context-overflow error, and `max_tokens` is bounded by remaining context. Reaching the token/context allowance reports `length`; a configured `eos_token_ids` hit reports `stop`; callback cancellation reports `cancelled`; exceptions report `error`. NPU also enforces the compiled prompt window separately: a prompt exceeding that window is rejected before KV setup or inference even when it fits the total context. Python maps this to `ContextLengthError`.
- Each token is one synchronous `infer()` on the pooled request; the model serializes access with a mutex. There is no continuous batching or cross-request NPU batching. Optional speculative decoding (`speculative` + `spec-max-tokens`) makes the graph emit K candidates per step under greedy decoding and accepts them in order: it roughly doubles decode speed on highly predictable text (repetition, dictation) and usually gives nothing on free-form text. With automatic NPU tuning, local short-prompt greedy runs measured about 40–70 ms per subsequent decode step; the first output also includes prefill. That remains far below GPU throughput and must not be extrapolated to other models or workloads.
- Each step detokenizes the entire generated id sequence and emits only the new stable suffix. A trailing possibly incomplete UTF-8 replacement character (U+FFFD) is held until later tokens complete it. The EOS token itself is not emitted as text.
- Prefill time covers the first infer step; decode time runs from after that step to completion; TTFT runs from generation entry until the first event is delivered. Reported token counts are real kernel counts.
- The NPU path cannot directly compile the dynamic `(?,?)` IR. When the device string contains `NPU`, compilation adds `NPU_USE_NPUW=YES`, `NPUW_LLM=YES`, derives batch/seq axes from the rank-4 `ReadValue` state (local `[?,8,0,128]` → batch 0, seq 2), sets the static KV windows, then calls `compile_model`. Other devices omit these properties and use the original dynamic inputs.
- `npu-max-prompt-len` and `npu-min-response-len` configure the static windows. When unset, `DEVICE_ARCHITECTURE` selects defaults: `3720` (Meteor Lake) uses prompt 256 / response 64; other or unknown architectures use 1024 / 128. Positive values are rounded up to multiples of 64 by the kernel, and effective context is their sum (320 by default, not 4096). Smaller windows restrict accepted prompts or continuation length; reducing static KV/state overhead is not a guarantee of linearly faster inference. Measured locally, the fixed per-request prefill cost grows superlinearly with the prompt window (~106 ms@64, 147 ms@128, 322 ms@256, 645 ms@512, nearly independent of prompt length), while decode steps get slightly faster with a larger window (~51 ms@64, 41 ms@512); the 256 default balances both. Loading several NPU models in one process (e.g. a K=1 and a speculative K=8 instance) fails with the driver error `ZE_RESULT_ERROR_INVALID_NATIVE_BINARY` (BufferInfo index clash) at 256-token windows; 512 is stable, so use 512 or separate processes for multi-instance setups.
- `npu-compiler-dq` controls compiler dynamic quantization. `null` (auto) sets `NPU_COMPILER_DYNAMIC_QUANTIZATION=NO` on `3720`, leaves the driver default on other architectures, while `true` / `false` force it on or off, including off on other NPUs. These compilation properties apply only to NPU.
- `npu-fold` controls NPUW layer folding. `null` (auto) sets `NPUW_FOLD=NO` on `3720`: folding (`NPUW_FOLD=YES`) packs each layer into a callable function whose per-call prologue/epilogue and closure unpack cost about 1.02 s per decode step on NPU 3720; unfolding (`NPUW_FOLD=NO`) inlines every layer and drops the step to about 40–70 ms at the price of a ~3-minute first compile. The kernel always sets `NPUW_CACHE_DIR` to `<model dir>/npu_cache/` to persist compiler outputs (warm loads take ~7 s; a read-only model directory only loses the cache). `true` / `false` force folding/unfolding.
- Controlled local comparison on one NPU with `Qwen3-1.7B-int8-ov`, greedy decoding, beam set correctly, and the same batch of four steps: dynamic quantization on costs 6.06 s per step; off but folded, 1.02 s; off and unfolded (auto), 0.047–0.055 s, with the end-to-end native kernel decoding 16 tokens of a second request in 0.658 s (~41 ms per step). These are measurements for this model, machine, and generation setup, not guarantees for other NPUs or workloads; other model precisions and longer loads need their own measurements.

### Sampling and logprobs

`sample_token` reads output raw float logits on the host and mirrors the host semantics of `jesdga95/basalt`'s CUDA sampler:

1. Add `logit_bias` to raw logits. When the `penalty_last_n` history window (prompt plus generated tokens) is nonempty, apply repetition, presence, and frequency penalties by occurrence count.
2. `temperature <= 0` is greedy: bias and penalties still apply; finite ties take the smaller id.
3. Otherwise sort by descending logit, smaller id on ties, and truncate to top-k (`top_k<=0` or at least vocabulary size means off; the kernel accepts larger k, while API advanced-sampling rules impose another limit).
4. Apply top-a, TFS, then locally typical; then top-p and min-p.
5. Temperature stage: when `dynatemp_min != dynatemp_max`, interpolate a dynamic temperature from normalized entropy of the survivors and `dynatemp_exponent`; otherwise use fixed temperature. Divide by temperature. If `smoothing_factor>0`, apply the quadratic/cubic relative-to-max logit reshaping selected by `smoothing_curve`.
6. XTC uses an independent Philox purpose 3 draw to decide whether it fires, reads probabilities **after temperature and smoothing**, and drops the leading prefix with probability at least `xtc_threshold` with chance `xtc_probability`, retaining at least one candidate.
7. Softmax the final survivors and draw categorically using a Philox purpose 0 uniform. Both share seed but keep counter/purpose separate.

Philox4x32-10 is reproduced on the host. `seed` is `0..2^64-1`; omitted (`-1`) uses random entropy. The counter is the generated-token index. A fixed seed feeds deterministic logits through the same chain for both greedy and sampling.

`logprobs` is a separate raw-head diagnostic: natural log-softmax over the **untouched raw logits before bias, penalties, filtering, scaling, or temperature**, considering finite logits only. `top_logprobs` takes raw logits in descending order (ties smaller id) and their raw log-probabilities. These diagnostics do not influence selection. Non-finite raw logits are skipped for finite statistics, and infinities are left for the JSON layer; tiny numerical differences versus PyTorch/NumPy log-softmax have not been checked value-by-value on a real model.

## `openvino` backend (Python probe)

[engine/openvino.py](../../src/jingshe/engine/openvino.py): `available()` imports `openvino`, builds `ov.Core()`, and lists devices, returning separate reasons for missing library and no device. `load()` checks the path and calls `core.compile_model(path, device, {"PRECISION": _PRECISION[precision]})` (FP16/FP32/INT8/INT4), wrapping failures in `ModelLoadError`. It only probes and compiles: `generate()` currently raises an error pointing to `native`, and it has no tokenizer. Install the extra with `uv pip install -e ".[openvino]"` (`openvino>=2024.4`); NPU also needs the runtime plugin and driver.

## `mock` backend

[engine/mock.py](../../src/jingshe/engine/mock.py): `available()` always succeeds; it needs no device and loads no weights. `max-context` is stored but mock does not reject on it. `MockModel` tokenizes/detokenizes as Unicode code points. `_complete` echoes the prompt tail as `[mock:<alias>] echo: …` (up to 200 characters). Detailed streaming emits one event per five characters, reports `length` when `max_tokens` truncates characters and `stop` otherwise, supports cancellation, and returns fixed mock logprobs when requested. It is for the service, queue, API, and UI tests, not representative model quality or performance.

## Adding a backend

1. Implement `Backend`/`LoadedModel`, including detailed streaming and tokenizer capability, in `src/jingshe/engine/<vendor>.py`.
2. Register it in `_BACKENDS` in [engine/registry.py](../../src/jingshe/engine/registry.py).
3. Add the name to the `ModelConfig.backend` enum in [config.py](../../src/jingshe/config.py) and to the docs.
4. For C++, implement under `native/src/`, declare the factory in `native/include/jingshe/backend.h`, gate it with a CMake option in [native/CMakeLists.txt](../../native/CMakeLists.txt), and wire it in `bindings.cpp`.
5. Add unit/integration tests for availability, load failure, contract streaming, cancellation, context mapping, and HTTP status. Validate real hardware separately as a controlled smoke test, never as an ordinary automated test.

Build commands, troubleshooting, and pre-commit checks are in [development.md](development.md).
