# Development

## Environment

Python ≥ 3.11 is required (verified locally on 3.14.2). Dependencies are few: `fastapi`, `uvicorn`, `pydantic`; tests add `pytest` + `httpx`; OpenVINO is an optional extra.

```powershell
uv venv .venv
uv pip install -e ".[dev]"                    # mock path only
uv pip install -e ".[dev,openvino]"           # when OpenVINO is needed
```

The package uses a `src/` layout and pytest's `pythonpath` already points at `src`, so tests run even without installing (`[tool.pytest.ini_options]` in `pyproject.toml`).

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q          # full suite, about a second
.venv\Scripts\python.exe -m pytest tests/test_api.py -q
```

Three files, one per layer:

| File | Covers |
| --- | --- |
| `tests/test_config.py` | Example config loads, alias defaults to the file stem, kebab-case mapping, unknown fields rejected |
| `tests/test_engine.py` | Mock generation and streaming, unknown model error, duplicate alias rejected, `health()` loads nothing |
| `tests/test_api.py` | `/health`, `/v1/models`, streaming and non-streaming chat, 404, auth |

Tests use `backend: "mock"`, so they need no device or third-party runtime and run anywhere, including CI. When the backend contract changes, these three files are the first regression net.

`fastapi.testclient` prints a `StarletteDeprecationWarning` under newer httpx; that is an upstream deprecation notice, unrelated to this project.

## Native kernel

```powershell
cmake -S native -B native/build               # builds the mock backend only
cmake -S native -B native/build -DJINGSHE_WITH_OPENVINO=ON
cmake --build native/build
```

C++20. Without `JINGSHE_WITH_PYTHON` this produces the static library `libjingshe_kernel.a`. Without OpenVINO installed, CMake prints `OpenVINO kernel: disabled (...)` and skips `openvino_backend.cpp` instead of failing — deliberate, so a pure-Python environment can still build the mock kernel.

The default `backend: "native"` needs the pybind11 extension module `jingshe_kernel` (install `pybind11` and the OpenVINO extra first; paths below assume the `.venv` layout and a local CMake with Visual Studio):

```powershell
$py = (Resolve-Path .venv\Scripts\python.exe).Path
$site = (Resolve-Path .venv\Lib\site-packages).Path
cmake -S native -B native/build -DJINGSHE_WITH_OPENVINO=ON -DJINGSHE_WITH_PYTHON=ON `
  -DPython3_EXECUTABLE="$py" `
  -DOpenVINO_DIR="$site\openvino\cmake" `
  -Dpybind11_DIR="$site\pybind11\share\cmake\pybind11"
cmake --build native/build --config Release
```

The artifact is `native/build/py/Release/jingshe_kernel*.pyd`; [engine/native.py](../../src/jingshe/engine/native.py) adds that directory to `sys.path` automatically, or point `PYTHONPATH` at it. `tests/test_kernel.py` skips when the module is not built (so only the mock kernel contract is covered); once built it exercises the binding on the `.venv` Python. Real NPU / CPU generation is not part of the automated suite (slow and device-dependent) and needs a manual smoke run.

`native/build/` is gitignored.

## Troubleshooting with doctor

```powershell
.venv\Scripts\jingshe.exe -c jingshe_config.json doctor
```

One line per backend, one per model:

```
[ok] backend mock: always available
[ok] model tiny: loaded on NPU
```

Common failures and fixes:

| Output | Cause | Fix |
| --- | --- | --- |
| `openvino is not installed: No module named 'openvino'` | Extra not installed | `uv pip install -e ".[openvino]"` |
| `no OpenVINO device` | Library present, no usable device | Check the NPU/GPU driver, or set `device` to `CPU` to validate the path first |
| `model 'x': path not found: ...` | Wrong `model` path | Verify the path; relative paths resolve against the **working directory at startup** |
| `model 'x': compile failed on NPU: ...` | Device/model/precision mismatch | Change `device` or lower `precision` |
| `[fail] config not found: ...` | Config file missing (exit code 2) | Copy `jingshe_config.example.json` |

Note that `doctor` really loads models (occupying device and memory); the process exit releases them. For status without the cost, use `GET /health`.

## Before committing

```powershell
.venv\Scripts\python.exe -m pytest -q
cmake -S native -B native/build && cmake --build native/build
```

When changing the contract in `engine/base.py` or `native/include/jingshe/backend.h`, change both sides and update the contract snippets in [docs/zh/backends.md](../zh/backends.md) / [docs/en/backends.md](backends.md).
