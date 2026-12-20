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


@pytest.mark.skipif(
    not os.environ.get("JINGSHE_REAL_NPU_MODEL"),
    reason="set JINGSHE_REAL_NPU_MODEL to an OpenVINO IR directory to run the real-device smoke test",
)
def test_real_model_stream_omits_prompt():
    """Regression: detokenizing the full sequence must not emit its prompt prefix.

    Opt-in because it compiles a real model on the device and runs two decode
    steps (seconds to tens of seconds). JINGSHE_REAL_NPU_DEVICE defaults to NPU.
    """
    from jingshe.config import ModelConfig
    from jingshe.engine.base import GenerationParams
    from jingshe.engine.native import NativeBackend
    from jingshe.engine.template import render_and_count

    user = "你好，请用一句话介绍你自己。"
    backend = NativeBackend()
    model = backend.load(
        ModelConfig(
            model=os.environ["JINGSHE_REAL_NPU_MODEL"],
            alias="real-smoke",
            backend="native",
            device=os.environ.get("JINGSHE_REAL_NPU_DEVICE", "NPU"),
            max_context=8192,
        )
    )
    try:
        prompt = render_and_count(model, [{"role": "user", "content": user}], enable_thinking=False).text
        stream = model.stream_detailed(prompt, GenerationParams(max_tokens=2, temperature=0.0))
        events = list(stream)
    finally:
        model.close()

    assert stream.result.ok
    assert len(events) == 2
    assert "".join(event.text for event in events) == "我是一个"
    assert all(event.text and prompt not in event.text and user not in event.text for event in events)
