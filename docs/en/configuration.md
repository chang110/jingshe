# Configuration

The configuration is a UTF-8 JSON file validated by Pydantic; unknown fields are rejected. The root [`jingshe_config.example.json`](../../jingshe_config.example.json) is a complete template.

## Top level

| Field | Default | Meaning |
| --- | --- | --- |
| `version` | required | Must be `1` |
| `models` | `[]` | Model entries (below) |
| `server` | `{}` | Listener and access settings |
| `log-level` | `"info"` | `debug`, `info`, `warning`, or `error` |
| `default-priority` | `0` | Integer `-100..100`; larger values are admitted first. HTTP does not yet expose a per-request priority |

## `models[]`

| Field | Default | Constraints and role |
| --- | --- | --- |
| `model` | required | Model package path. For `native`, a directory with `openvino_model.xml/.bin` and tokenizer IR |
| `alias` | path stem | Public model name; duplicate aliases fail startup |
| `backend` | `"native"` | `native` (C++ kernel, production generation path), `openvino` (Python probe/compile only), or `mock` |
| `device` | `"NPU"` | OpenVINO device such as `CPU`, `GPU`, `AUTO`, `MULTI:CPU,GPU`; `NPU` enables the NPUW LLM compile properties |
| `precision` | `"fp16"` | `fp16`, `fp32`, `int8`, or `int4`; configuration metadata |
| `max-context` | `4096` | `1..1000000`; requested context limit. `native` uses the smaller of this and the runtime limit, and rejects prompts beyond the effective context. The default NPU static window is only 320; see [Backends](backends.md) |
| `npu-max-prompt-len` | `null` | `null` or `64..1000000`; NPUW static prompt window, rounded up to a multiple of 64. `null` selects 256 on NPU 3720 and 1024 elsewhere. NPU only |
| `npu-min-response-len` | `null` | `null` or `64..1000000`; NPUW static response window, rounded up to a multiple of 64. `null` selects 64 on NPU 3720 and 128 elsewhere. NPU only |
| `npu-tiles` | `null` | `null` or `1..8`; forces the driver `NPU_TILES` value. `null` keeps the NPUW default (single tile on 3720; two tiles measured slower here). Changes the compiled graph and requires a cache recompile. NPU only |
| `npu-prefill-hint` | `null` | `null`, `DYNAMIC`, or `STATIC`; NPUW prefill mode hint. `null` keeps the default (measured no difference here). Changes the compiled graph and requires a cache recompile. NPU only |
| `npu-compiler-dq` | `null` | `null`, `true`, or `false`; compiler dynamic quantization. `null` disables it automatically on NPU 3720 and keeps the driver default elsewhere; booleans force the setting. NPU only |
| `npu-fold` | `null` | `null`, `true`, or `false`; NPUW layer folding. `null` automatically sets `NPUW_FOLD=NO` on NPU 3720 (~40–70 ms per decode step, ~3-minute first compile cached under the model directory `npu_cache/`, ~7 s warm loads), keeps the driver default elsewhere; booleans force folding (`true`) or unfolding (`false`). NPU only |
| `device-id` | `0` | Reserved device index |
| `max-num-seqs` | `1` | `1..64`; maximum concurrent generations (execution slots) for this model |
| `max-queue` | `0` | `0..4096`; maximum **waiting** requests, `0` means unbounded. Full queues return 429 `queue_full` |
| `queue-timeout-ms` | `30000` | `0..86400000`; maximum wait for a slot, `0` means unbounded. Timeout returns 503 `queue_timeout` |

## `server`

| Field | Default | Meaning |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | Bind address |
| `port` | `8080` | `1..65535` |
| `api-keys` | `[]` | When non-empty, accept `Authorization: Bearer <key>` or `x-api-key: <key>`; `/health` stays open |
| `cors-origins` | `[]` | When non-empty, allow these origins with all methods and headers |

## Admission and lifecycle

- Every model has its own `ModelGate`. Equal-priority tickets are FIFO; running requests occupy `max-num-seqs` slots and waiting requests do not count as active.
- Queue-full and timeout map to 429 and 503. A paused model rejects new admission with 503 `model_paused`; waiting requests remain queued until resume or timeout.
- `pause` stops admission without releasing weights. `unload` closes only an idle model. `sleep` closes an idle loaded model and remembers the asleep state; `load` on an asleep model returns 503. `wake` clears asleep/paused state; a later request or explicit `load` reloads weights.

Invalid JSON, a wrong `version`, unknown fields, duplicate aliases, or out-of-range values make `doctor` exit non-zero and `serve` refuse to start. Sampling is configured per request, not in this file; see the [API guide](api.md).
