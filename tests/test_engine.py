import pytest

from jingshe.config import ModelConfig, ServiceConfig
from jingshe.engine import Engine, GenerationParams, ModelNotFoundError
from jingshe.engine import native
from jingshe.engine.native import NativeBackend, NativeModel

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


def test_native_load_forwards_npu_windows_and_clamps_effective_context(monkeypatch):
    calls = []

    class FakeModel:
        def context_length(self):
            return 576

        def max_prompt_length(self):
            return 512

        def close(self):
            pass

    class FakeBackend:
        def load(self, *args, **kwargs):
            calls.append((args, kwargs))
            return FakeModel()

    monkeypatch.setattr(native, "_kernel", object())
    monkeypatch.setattr(NativeBackend, "_get_cpp_backend", lambda self: FakeBackend())
    monkeypatch.setattr(
        native,
        "read_model_metadata",
        lambda path: {"max_context": 8192, "eos_token_ids": [2], "chat_template": "", "model_type": "qwen3"},
    )
    config = ModelConfig(
        model="fake-ir",
        device="NPU",
        max_context=8192,
        npu_max_prompt_len=256,
        npu_min_response_len=64,
    )
    model = NativeBackend().load(config)
    assert calls == [
        (
            ("fake-ir", "fake-ir", "NPU"),
            {
                "max_context": 8192,
                "npu_max_prompt_len": 256,
                "npu_min_response_len": 64,
                "npu_compiler_dq": -1,
                "npu_fold": -1,
                "npu_spec_tokens": 0,
                "npu_tiles": 0,
                "npu_prefill_hint": "",
            },
        )
    ]
    assert model.max_context == 576
    assert model.max_prompt_tokens == 512
    limited = NativeBackend().load(ModelConfig(model="fake-ir", device="NPU", max_context=256))
    assert limited.max_context == 256
