"""Native C++ kernel backend: generation runs inside jingshe_kernel (pybind11).

Production path: Python is the HTTP/queue/template shell while the autoregressive
loop, sampling pipeline, logprobs and tokenizer run in C++ against OpenVINO.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
from pathlib import Path

from .base import (
    Backend,
    GenerationParams,
    GenerationResult,
    GenerationStream,
    LoadedModel,
    ModelInferenceError,
    ModelLoadError,
    TokenEvent,
)


def _add_openvino_dll_dirs() -> None:
    try:
        import openvino
    except ImportError:
        return
    libs = Path(openvino.__file__).parent / "libs"
    if libs.is_dir():
        try:
            os.add_dll_directory(str(libs))
        except (OSError, AttributeError):
            pass


_add_openvino_dll_dirs()


def _register_tokenizers_extension() -> None:
    if os.environ.get("OPENVINO_TOKENIZERS_PATH_GENAI"):
        return
    try:
        import openvino_tokenizers
    except ImportError:
        return
    lib_dir = Path(openvino_tokenizers.__file__).parent / "lib"
    name = "openvino_tokenizers.dll" if sys.platform == "win32" else (
        "libopenvino_tokenizers.dylib" if sys.platform == "darwin" else "libopenvino_tokenizers.so")
    lib = lib_dir / name
    if lib.is_file():
        os.environ["OPENVINO_TOKENIZERS_PATH_GENAI"] = str(lib)


_register_tokenizers_extension()


def _import_kernel():
    try:
        import jingshe_kernel

        return jingshe_kernel
    except ImportError:
        pass
    build_py = Path(__file__).resolve().parents[3] / "native" / "build" / "py" / "Release"
    if build_py.is_dir() and str(build_py) not in sys.path:
        sys.path.insert(0, str(build_py))
        try:
            import jingshe_kernel

            return jingshe_kernel
        except ImportError:
            return None
    return None


try:
    _kernel = _import_kernel()
except ImportError:
    _kernel = None


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_model_metadata(model_path: str) -> dict:
    """Read model-package facts used by templates, context limits and EOS."""
    root = Path(model_path)
    directory = root if root.is_dir() else root.parent
    config = _read_json(directory / "config.json")
    generation = _read_json(directory / "generation_config.json")
    tokenizer = _read_json(directory / "tokenizer_config.json")
    eos: list[int] = []
    for source in (config.get("eos_token_id"), generation.get("eos_token_id")):
        values = source if isinstance(source, list) else [source]
        for value in values:
            if isinstance(value, int) and value not in eos:
                eos.append(value)
    max_context = config.get("max_position_embeddings")
    return {
        "max_context": max_context if isinstance(max_context, int) else 4096,
        "eos_token_ids": tuple(eos),
        "bos_token_id": config.get("bos_token_id") if isinstance(config.get("bos_token_id"), int) else None,
        "chat_template": tokenizer.get("chat_template") if isinstance(tokenizer.get("chat_template"), str) else "",
        "model_type": config.get("model_type", ""),
        "thinking": bool("enable_thinking" in tokenizer.get("chat_template", "")),
    }


def _to_cpp_params(params: GenerationParams):
    gp = _kernel.GenerationParams()
    for name in (
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "penalty_last_n",
        "seed",
        "tfs",
        "typical",
        "top_a",
        "xtc_probability",
        "xtc_threshold",
        "dynatemp_min",
        "dynatemp_max",
        "dynatemp_exponent",
        "smoothing_factor",
        "smoothing_curve",
        "logprobs",
        "top_logprobs",
    ):
        setattr(gp, name, getattr(params, name))
    gp.stop = list(params.stop)
    gp.logit_bias = {int(k): float(v) for k, v in params.logit_bias.items()}
    return gp


class _NativeStream(GenerationStream):
    """Consumes the C++ detailed stream through a thread-safe queue."""

    def __init__(self, model: "NativeModel", prompt: str, params: GenerationParams):
        super().__init__()
        self._model = model
        self._prompt = prompt
        self._params = params
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    def cancel(self) -> None:
        self._cancel.set()

    def __iter__(self):
        q: queue.Queue = queue.Queue()
        logged = self._params.logprobs
        max_ctx = self._model.max_context

        def on_event(payload: dict) -> bool:
            if self._cancel.is_set():
                return False
            if logged:
                top = tuple((int(i), float(v)) for i, v in payload.get("top_logprobs", ()))
                event = TokenEvent(
                    text=payload["text"],
                    id=int(payload["id"]),
                    logprob=float(payload["logprob"]),
                    top_logprobs=top[: self._params.top_logprobs] if self._params.top_logprobs > 0 else (),
                )
            else:
                event = TokenEvent(text=payload["text"], id=int(payload["id"]))
            q.put(("ev", event))
            return True

        def run() -> None:
            try:
                gp = self._kernel_params()
                if gp.eos_token_ids is None or len(gp.eos_token_ids) == 0:
                    gp.eos_token_ids = list(self._model.eos_token_ids)
                raw = self._model._py.generate_detailed(self._prompt, gp, on_event)
                q.put(("done", raw))
            except BaseException as exc:  # noqa: BLE001 - delivered to consumer
                q.put(("err", exc))

        self._thread = threading.Thread(target=run, name="jingshe-native-decode", daemon=True)
        self._thread.start()
        while True:
            kind, payload = q.get()
            if kind == "ev":
                yield payload
            elif kind == "err":
                raise ModelInferenceError(f"native kernel failed: {payload}") from payload
            else:
                raw = payload
                break
        self.result = GenerationResult(
            ok=bool(raw.get("ok", False)),
            cancelled=bool(raw.get("cancelled", False)),
            finish_reason=str(raw.get("finish_reason", "error")),
            error=str(raw.get("error", "")),
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            completion_tokens=int(raw.get("completion_tokens", 0)),
            prefill_ms=float(raw.get("prefill_ms", 0.0)),
            decode_ms=float(raw.get("decode_ms", 0.0)),
            ttft_ms=float(raw.get("ttft_ms", 0.0)),
            profile={str(k): float(v) for k, v in raw.get("profile", {}).items()},
        )
        if self._cancel.is_set():
            self.result.cancelled = True
            self.result.finish_reason = "cancelled"
        if not self.result.ok:
            error = self.result.error or "native generation failed"
            if "exceeding max context" in error:
                from .base import ContextLengthError

                raise ContextLengthError(error)
            raise ModelInferenceError(error)

    def _kernel_params(self):
        gp = _to_cpp_params(self._params)
        gp.max_context = self._model.max_context
        gp.max_prompt_length = self._model.max_prompt_tokens
        gp.eos_token_ids = list(self._model.eos_token_ids)
        return gp


class NativeModel(LoadedModel):
    tokenizer_capable = True

    def __init__(self, name: str, device: str, py_model, metadata: dict | None = None):
        super().__init__(name, "native", device)
        self._py = py_model
        meta = metadata or {}
        self.max_context = int(meta.get("max_context", 4096))
        self.max_prompt_tokens = int(meta.get("max_prompt_tokens", 0))
        self.eos_token_ids: tuple[int, ...] = tuple(meta.get("eos_token_ids", ()))
        self.chat_template: str = str(meta.get("chat_template", ""))
        self.model_type: str = str(meta.get("model_type", ""))
        self.thinking_capable: bool = bool(meta.get("thinking", False))

    def generate(self, prompt: str, params: GenerationParams) -> str:
        stream = self.stream_detailed(prompt, params)
        return "".join(event.text for event in stream)

    def stream(self, prompt: str, params: GenerationParams):
        for event in self.stream_detailed(prompt, params):
            if event.text:
                yield event.text

    def stream_detailed(self, prompt: str, params: GenerationParams) -> GenerationStream:
        return _NativeStream(self, prompt, params)

    def tokenize(self, text: str) -> list[int]:
        return list(self._py.tokenize(text))

    def detokenize(self, ids: list[int]) -> str:
        return self._py.detokenize([int(i) for i in ids])

    def close(self) -> None:
        self._py.close()


class NativeBackend(Backend):
    name = "native"
    _cpp_backend = None

    def _get_cpp_backend(self):
        if NativeBackend._cpp_backend is None:
            NativeBackend._cpp_backend = _kernel.make_openvino_backend()
        return NativeBackend._cpp_backend

    def available(self) -> tuple[bool, str]:
        if _kernel is None:
            return False, "jingshe_kernel module not built (see native/CMakeLists.txt)"
        try:
            return self._get_cpp_backend().available()
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    def load(self, config) -> LoadedModel:
        if _kernel is None:
            raise ModelLoadError("jingshe_kernel module not built (see native/CMakeLists.txt)")
        try:
            py_model = self._get_cpp_backend().load(
                config.model,
                config.name,
                config.device,
                max_context=config.max_context,
                npu_max_prompt_len=config.npu_max_prompt_len or 0,
                npu_min_response_len=config.npu_min_response_len or 0,
                npu_compiler_dq=-1 if config.npu_compiler_dq is None else int(config.npu_compiler_dq),
                npu_fold=-1 if config.npu_fold is None else int(config.npu_fold),
                npu_spec_tokens=0 if not config.speculative else (config.spec_max_tokens or 8),
                npu_tiles=0 if config.npu_tiles is None else config.npu_tiles,
                npu_prefill_hint="" if config.npu_prefill_hint is None else config.npu_prefill_hint,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(f"model '{config.name}': {exc}") from exc
        meta = read_model_metadata(config.model)
        # Explicit configuration wins over package metadata, but the runtime's
        # compiled context envelope (e.g. NPUW's static KV windows) is a hard
        # upper bound. Report that effective limit through /metrics and use it
        # to bound generation before the driver can fail on overflow.
        limit = config.max_context
        runtime_limit = int(py_model.context_length()) if hasattr(py_model, "context_length") else 0
        if runtime_limit > 0:
            limit = min(limit, runtime_limit)
        meta["max_context"] = limit
        prompt_limit = int(py_model.max_prompt_length()) if hasattr(py_model, "max_prompt_length") else 0
        meta["max_prompt_tokens"] = min(limit, prompt_limit) if prompt_limit > 0 else limit
        return NativeModel(config.name, config.device, py_model, meta)
