"""C++ kernel binding tests (skipped when the pybind11 module is not built).

Build with:
  cmake -S native -B native/build -DJINGSHE_WITH_PYTHON=ON ...
  cmake --build native/build --config Release
The module is imported from native/build/py/Release via PYTHONPATH.
"""

import os
import sys
from pathlib import Path

import pytest


def _add_openvino_dlls() -> None:
    """jingshe_kernel links openvino.dll, which lives inside the wheel."""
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


_add_openvino_dlls()

# Make the built module importable without requiring PYTHONPATH.
_BUILD_PY = Path(__file__).resolve().parents[1] / "native" / "build" / "py" / "Release"
if _BUILD_PY.is_dir() and str(_BUILD_PY) not in sys.path:
    sys.path.insert(0, str(_BUILD_PY))

py = pytest.importorskip("jingshe_kernel", reason="jingshe_kernel not built; build native/ first")


def test_mock_backend_contract():
    backend = py.make_mock_backend()
    assert backend.name() == "mock"
    ok, reason = backend.available()
    assert ok and reason


def test_mock_generate_streams_tokens():
    model = py.make_mock_backend().load("/fake", "echo", "CPU")
    tokens: list[str] = []
    params = py.GenerationParams()
    params.max_tokens = 8
    ok = model.generate("hello", params, tokens.append)
    assert ok
    assert tokens and "hello" in tokens[0]
    model.close()