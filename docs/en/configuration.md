# Configuration

The config file is JSON, `jingshe_config.json` by default (override with `jingshe -c <path>`). It is loaded by `load_config()` in [config.py](../../src/jingshe/config.py) and validated into `ServiceConfig` with pydantic.

## Top-level fields

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `version` | int | `1` | Config format version; only `1` is accepted |
| `models` | array | `[]` | Model entries, see below |
| `server` | object | see below | Listen address and auth |
| `log-level` | string | `info` | `debug` / `info` / `warning` / `error`; also applied to uvicorn |

`server` sub-fields:

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `host` | string | `127.0.0.1` | Bind address |
| `port` | int | `8080` | Bind port, 1–65535 |
| `api-keys` | array | `[]` | Allowed Bearer tokens; an empty list disables auth |

## Model entries

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `model` | string | required | Model package path; `native` needs an OpenVINO export directory (see [backends.md](backends.md)) |
| `alias` | string | file stem | Public model name, i.e. the `model` field in API requests |
| `backend` | string | `native` | `native` (C++ kernel, generates) / `openvino` (Python probe + compile, no generation yet) / `mock` |
| `device` | string | `NPU` | OpenVINO device: `NPU` / `GPU` / `CPU` / `AUTO` / `MULTI:{...}` |
| `precision` | string | `fp16` | `fp16` / `fp32` / `int8` / `int4`; only the Python `openvino` backend uses it for the `PRECISION` compile hint — `native` compiles with the IR's own precision |
| `max-context` | int | `4096` | Context limit, 1–1000000 |
| `device-id` | int | `0` | Device index for multi-device setups |

snake_case spellings (`max_context`, `device_id`, `api_keys`, `log_level`) work too.

## Validation rules

- **Unknown fields are rejected** (`extra="forbid"`). A typo fails at startup with the pydantic error detail instead of being silently dropped.
- **Aliases are unique.** Two entries resolving to the same alias make the `Engine` constructor raise `ValueError: duplicate model alias in configuration`.
- **Enums are closed.** `backend`, `precision`, `version`, and `log-level` accept only the listed values.
- **Paths are not checked for existence.** Config validation only covers types and ranges; whether `model` exists is discovered at load time, surfacing as HTTP 503 on `/v1/chat/completions` and `[fail] model ...` in `doctor`.

## Examples

Single model on OpenVINO ([jingshe_config.example.json](../../jingshe_config.example.json)):

```json
{
  "version": 1,
  "log-level": "info",
  "models": [
    {
      "model": "models/qwen3-4b-openvino",
      "alias": "qwen3",
      "backend": "openvino",
      "device": "NPU",
      "precision": "int4",
      "max-context": 8192
    }
  ],
  "server": { "host": "127.0.0.1", "port": 8080, "api-keys": [] }
}
```

Development config without an NPU (all mock, with auth):

```json
{
  "version": 1,
  "models": [
    { "model": "models/tiny-a", "backend": "mock", "alias": "tiny-a" },
    { "model": "models/tiny-b", "backend": "mock" }
  ],
  "server": { "port": 8080, "api-keys": ["local-dev-key"] }
}
```

The second entry has no `alias`, so its public name comes from the file stem: `tiny-b`.

## Command line

```
jingshe [-c CONFIG] {doctor,serve,version}
```

`-c/--config` is a global option and must come **before** the subcommand: `jingshe -c other.json doctor`, not `jingshe doctor -c other.json`.

| Subcommand | Behaviour | Exit code |
| --- | --- | --- |
| `doctor` | Calls `available()` per backend, then tries to load each model, one line per result | 0 all pass; 1 any failure; 2 missing/invalid config |
| `serve` | Sets the log level, then runs uvicorn | 0 on clean exit |
| `version` | Prints the version | 0 |

`doctor` **actually loads models** (occupying device and memory); `/health` does not. Use `/health` when you want status without the resource cost.
