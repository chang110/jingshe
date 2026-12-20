import pytest

from jingshe.config import ServiceConfig
from jingshe.engine import Engine, GenerationParams, ModelNotFoundError
from jingshe.engine import native
from jingshe.engine.native import NativeModel

PARAMS = GenerationParams()


def build(*models) -> Engine:
    return Engine(ServiceConfig.model_validate({"models": list(models)}))


def test_mock_backend_generates_and_streams():
    model = build({"model": "models/tiny", "backend": "mock", "alias": "tiny"}).get("tiny")
    text = model.generate("user: hi", PARAMS)
    assert "echo" in text
    assert "".join(model.stream("user: hi", PARAMS)) == text


def test_unknown_model_raises():
    with pytest.raises(ModelNotFoundError, match="unknown model 'nope'"):
        build().get("nope")


def test_duplicate_alias_is_rejected():
    with pytest.raises(ValueError, match="duplicate model alias"):
        build({"model": "a", "backend": "mock"}, {"model": "b", "backend": "mock", "alias": "a"})


def test_health_reports_configured_models_without_loading():
    health = build({"model": "models/tiny", "backend": "mock"}).health()
    assert health["loaded"] is False
    assert health["models"]["tiny"] == "ready"


def test_native_stream_exposes_host_profile(monkeypatch):
    class FakeKernel:
        class GenerationParams:
            pass

    class FakeModel:
        def generate_detailed(self, prompt, params, emit):
            emit({"text": "ok", "id": 7})
            return {
                "ok": True,
                "finish_reason": "stop",
                "prompt_tokens": 2,
                "completion_tokens": 1,
                "profile": {"wall_ms": 1.5, "sample_ms": 0.25, "callback_ms": 0},
            }

    monkeypatch.setattr(native, "_kernel", FakeKernel())
    model = NativeModel("profile", "NPU", FakeModel(), {"max_context": 8192})
    stream = model.stream_detailed("prompt", GenerationParams(max_tokens=1))
    assert [event.text for event in stream] == ["ok"]
    assert stream.result.ok
    assert stream.result.profile == {"wall_ms": 1.5, "sample_ms": 0.25, "callback_ms": 0.0}
