# Development

## Environment

Python ≥ 3.11 is required (verified locally on 3.14). Runtime dependencies are `fastapi`, `uvicorn`, `pydantic`, and `jinja2`; tests add `pytest` and `httpx`; OpenVINO is the optional `openvino` extra. Native builds also require CMake ≥ 3.20, a C++20 compiler, `pybind11`, and an installed OpenVINO Runtime SDK.

```powershell
uv venv .venv
uv pip install -e ".[dev]"                    # mock and pure-Python tests
uv pip install -e ".[dev,openvino]"           # also Python OpenVINO for probing/compilation
```

The package uses a `src/` layout; `[tool.pytest.ini_options]` in `pyproject.toml` sets `pythonpath = ["src"]`, so tests also run without installing.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pytest tests/test_basalt_features.py -q
```

The suite currently collects 26 tests and needs no NPU by default:

| File | Coverage |
| --- | --- |
| `tests/test_config.py` | Example loads, alias defaults from model directory name, snake/kebab fields, unknown fields rejected |
| `tests/test_engine.py` | Mock generation/streaming, unknown model, duplicate alias, `health()` loads nothing |
| `tests/test_api.py` | Health/models, non-streaming chat and SSE, 404, authentication |
| `tests/test_basalt_features.py` | Fragmented stop, thinking split, tool call parsing, custom templates, priority/gate timeout/full/pause/lease, sampling parameters/logprobs/usage/metrics, Anthropic and Completions, pause/wake/sleep/load/unload lifecycle, busy unload refusal |
| `tests/test_kernel.py` | pybind11 mock backend contract plus an opt-in real-device regression that streaming text never contains the prompt prefix; skipped when the extension is not built or the environment variable is unset |

`fastapi.testclient` emits an upstream `StarletteDeprecationWarning` with newer `httpx`; this is unrelated to project code. Unit tests use `backend: "mock"`: they exercise HTTP, gate, parser, and metrics paths, not real model inference or numerical sampling equivalence.

The real-device regression is skipped by default. With a working OpenVINO IR and NPU, run it explicitly (it compiles the model and generates two greedy tokens, so its runtime depends on the device):

```powershell
$env:JINGSHE_REAL_NPU_MODEL = "models/Qwen3-1.7B-int8-ov"
.venv\Scripts\python.exe -m pytest tests/test_kernel.py -q
```

`JINGSHE_REAL_NPU_DEVICE` overrides the default `NPU`. The case only guards the streaming-prefix regression on a small controlled sample; it is not a numerical sampling-equivalence or performance benchmark.

## Native kernel

```powershell
# Static test library / mock kernel only
cmake -S native -B native/build
cmake --build native/build --config Release

# Full Python extension + OpenVINO (paths assume this checkout's .venv with pybind11 and OpenVINO SDK)
$py = (Resolve-Path .venv\Scripts\python.exe).Path
$site = (Resolve-Path .venv\Lib\site-packages).Path
cmake -S native -B native/build -DJINGSHE_WITH_OPENVINO=ON -DJINGSHE_WITH_PYTHON=ON `
  -DPython3_EXECUTABLE="$py" `
  -DOpenVINO_DIR="$site\openvino\cmake" `
  -Dpybind11_DIR="$site\pybind11\share\cmake\pybind11"
cmake --build native/build --config Release --parallel 8
```

- C++20. With `JINGSHE_WITH_PYTHON=ON`, `pybind11_add_module` produces `jingshe_kernel*.pyd` (normally under `native/build/py/Release/`, depending on whether the generator is multi-config); otherwise a static `jingshe_kernel` library is built.
- If OpenVINO is missing or `JINGSHE_WITH_OPENVINO` is off, only the mock backend builds and CMake prints `OpenVINO kernel: disabled (...)`; this allows an extension build on a development machine with no NPU.
- `engine/native.py` adds the checkout's `native/build/py/Release` to the import path. Other build directories need `PYTHONPATH` or the `.pyd` on an import path.
- Native validation has three levels: compile the binding and run the mock contract in `tests/test_kernel.py`; run the opt-in streaming regression and controlled HTTP/streaming samples on real hardware; compare sampling against basalt's independent forward numerics. `cmake --build ... --config Release` only establishes that the extension compiles. The automated suite does not load a real NPU IR by default, and the opt-in regression only covers prompt-prefix removal; the current C++ sampler has not been token-for-token compared with basalt on hardware. A release check should repeat controlled hardware smoke runs and report them separately, never infer them from pytest.
- `native/build/` and local verification outputs are gitignored; keep temporary scripts/logs out of commits.

## Native performance profiling

`scripts/profile_native.py` uses `NativeBackend` and the real chat template directly, without an HTTP server or mock numbers. Select the device explicitly, fix the seed and request parameters, and repeat the same protocol:

```powershell
.venv\Scripts\python.exe scripts/profile_native.py `
  --model models\Qwen3-1.7B-int8-ov --device NPU `
  --runs 3 --max-tokens 12 --temperature 0 --json > .tmp-run\profile.json
```

For each run, `stream.result.profile` breaks down host wall-clock time in milliseconds inside the native kernel: `lock_ms` (waiting for the per-model inference lock), `tokenize_ms`, `request_create_ms`, `baseline_detokenize_ms`, `input_prepare_ms`, `input_set_ms`, `prefill_infer_ms` (only the first `req.infer()`), `decode_infer_ms` (sum of subsequent `req.infer()` calls), `output_ms`, `sample_ms`, `detokenize_ms`, `callback_ms`, and `wall_ms`. `wall_ms` starts at native generation entry; the script's `outer_ms` also includes Python stream-thread and queue handoff plus construction of the native return value, and `unaccounted_in_profile_ms = wall_ms - sum(phases)` is residual overhead such as clock calls, loop control, and EOS/string checks. `prefill_ms`, `decode_ms`, and `ttft_ms` keep their existing API definitions: `decode_ms` includes inference, sampling, detokenization, and callbacks after the first token rather than pure NPU time.

These are not hardware counters, CPU-thread time, or an operator-level profile, and do not establish what happens inside the driver. Machine, compile cache, prompt length, generation length, and concurrency affect the numbers. Compare a change only under the same model, prompt, parameters, and warmed process, retaining the raw output. The script and the contract case in `tests/test_engine.py` do not replace a real-device regression.

## `doctor` troubleshooting

```powershell
.venv\Scripts\jingshe.exe -c jingshe_config.json doctor
```

Prints one `[ok] backend …` / `[fail] …` line per configured backend, then attempts each model and prints `[ok] model …` / `[fail] model …`. A missing/invalid config exits 2; any failed check exits 1. The example config's real model path must exist first; without an NPU/OpenVINO, set `backend: "mock"` to exercise the HTTP path.

| Output | Cause and handling |
| --- | --- |
| `jingshe_kernel module not built` | Extension is absent; build with the full command above and check `.pyd` ABI matches the interpreter |
| `model 'x': load failed on NPU: …` / missing tokenizer IR | Package lacks `openvino_model.xml` or separate tokenizer/detokenizer IRs; check layout, try `CPU` first |
| `model 'x': compile failed on NPU: Upper bounds are not specified` | Dynamic IR did not enter NPUW LLM mode; confirm device name contains `NPU`, matching plugin, or use `CPU` |
| `openvino is not installed` / missing DLL | Python `openvino` or native SDK/runtime DLLs missing or off path; check `openvino/libs` and `openvino_tokenizers` |
| `model 'x': ... exceeding max context` | Prompt tokens exceed `max-context`; raise the limit or shorten/template input |
| `doctor` loads models | It occupies device/memory and exits afterward; for passive status use service `GET /health` |

## Runtime debugging

- Start `jingshe -c <config> serve` with `backend: "mock"` and curl `/health`, `/v1/models`, `/slots`, `/status`, `/metrics` to isolate HTTP/config problems.
- Mock throughput, tokenizer, and logprobs are synthetic placeholders; do not use them to claim model quality or sampling precision.
- For gates inspect `/slots`: active/queued counts, slot task ids, wait queue, `admitted/timed_out/rejected_full`; `/metrics` adds latency histograms and error counters. Cancellation/race behavior is difficult for unit tests to cover exhaustively; changes in `runtime.py` deserve concurrent regression tests run repeatedly.
- Native thread exceptions return through the queue to Python. When changing C++ return structures, update `native/src/bindings.cpp`, `engine/native.py`, `engine/base.py`, and all documentation mirrors.

## Before committing

```powershell
.venv\Scripts\python.exe -m pytest -q
cmake --build native/build --config Release --parallel 8
git diff --check
git status --short
```

If the hardware path changed, record build configuration, device, model, prompt, parameters, output, and baseline for a fresh run. Do not label stale pre-change hardware measurements as current. When changing `engine/base.py` or the C++ contract in `native/include/jingshe/backend.h`, update both sides and the Chinese/English architecture, backend, API, config, and README docs together.
