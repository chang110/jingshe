import pytest

from jingshe.config import ServiceConfig
from jingshe.engine import Engine, GenerationParams, ModelNotFoundError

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