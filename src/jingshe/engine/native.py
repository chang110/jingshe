"""Native C++ kernel backend: generation runs inside jingshe_kernel (pybind11).

This is the production path: the Python layer stays a thin HTTP shell while the
autoregressive loop executes in C++ against OpenVINO. Falls back gracefully
(the backend reports unavailable) when the kernel module has not been built.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
from pathlib import Path

from .base import Backend, GenerationParams, LoadedModel, ModelLoadError


def _add_openvino_dll_dirs() -> None:
    """OpenVINO ships runtime DLLs inside the wheel; make them discoverable
    before importing jingshe_kernel, which links against openvino.dll."""
    try:
        import openvino
    except ImportError:
        return
    libs = Path(openvino.__file__).parent / "libs"
    if libs.is_dir():
        try:
            os.add_dll_directory(str(libs))
        except (OSError, AttributeError):
            pass  # non-Windows, or DLLs already resolvable via PATH


_add_openvino_dll_dirs()

def _register_tokenizers_extension() -> None:
    """openvino_tokenizer IR uses extension ops (SpecialTokensSplit etc.)
    registered by the openvino_tokenizers shared library. openvino.genai
    locates it via OPENVINO_TOKENIZERS_PATH_GENAI; follow the same convention
    so the C++ kernel can register it before reading the tokenizer IR."""
    if os.environ.get("OPENVINO_TOKENIZERS_PATH_GENAI"):
        return
    try:
        import openvino_tokenizers
    except ImportError:
        return
    lib_dir = Path(openvino_tokenizers.__file__).parent / "lib"
    if sys.platform == "win32":
        name = "openvino_tokenizers.dll"
    elif sys.platform == "darwin":
        name = "libopenvino_tokenizers.dylib"
    else:
        name = "libopenvino_tokenizers.so"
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
    # Development fallback: the locally built module next to the source tree.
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
except ImportError:  # kernel not built yet; backend reports unavailable
    _kernel = None


class NativeModel(LoadedModel):
    """Wraps a C++ kernel model; streams tokens through a queue."""

    def __init__(self, name: str, device: str, py_model):
        super().__init__(name, "native", device)
        self._py = py_model

    def _to_cpp_params(self, params: GenerationParams):
        gp = _kernel.GenerationParams()
        gp.max_tokens = params.max_tokens
        gp.temperature = params.temperature
        gp.top_p = params.top_p
        gp.stop = list(params.stop)
        return gp

    def generate(self, prompt: str, params: GenerationParams) -> str:
        return "".join(self.stream(prompt, params))

    def stream(self, prompt: str, params: GenerationParams):
        q: queue.Queue = queue.Queue()

        def on_token(token: str) -> None:
            q.put(("tok", token))

        def run() -> None:
            try:
                self._py.generate(prompt, self._to_cpp_params(params), on_token)
            except Exception as exc:  # noqa: BLE001 - surfaced as ModelLoadError
                q.put(("err", exc))
            finally:
                q.put(("done", None))

        threading.Thread(target=run, daemon=True).start()
        while True:
            kind, payload = q.get()
            if kind == "tok":
                yield payload
            elif kind == "err":
                raise ModelLoadError(str(payload))
            else:
                break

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
            py_model = self._get_cpp_backend().load(config.model, config.name, config.device)
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(f"model '{config.name}': {exc}") from exc
        return NativeModel(config.name, config.device, py_model)
