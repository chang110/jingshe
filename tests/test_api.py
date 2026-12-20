import pytest
from fastapi.testclient import TestClient

from jingshe.config import ServiceConfig
from jingshe.server import create_app


def client(**server) -> TestClient:
    config = ServiceConfig.model_validate(
        {"models": [{"model": "models/tiny", "backend": "mock", "alias": "tiny"}], "server": server}
    )
    return TestClient(create_app(config))


def test_health_and_models():
    with client() as c:
        assert c.get("/health").json()["models"]["tiny"] == "ready"
        assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["tiny"]


def test_chat_completion():
    with client() as c:
        body = {"model": "tiny", "messages": [{"role": "user", "content": "hi"}]}
        data = c.post("/v1/chat/completions", json=body).json()
        assert data["model"] == "tiny"
        content = data["choices"][0]["message"]["content"]
        assert "[mock:tiny] echo: " in content
        assert "<|im_start|>user" in content and "hi" in content
        assert data["choices"][0]["finish_reason"] == "stop"


def test_chat_completion_stream():
    with client() as c:
        body = {"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "stream": True}
        with c.stream("POST", "/v1/chat/completions", json=body) as response:
            chunks = [line for line in response.iter_lines() if line.startswith("data: ")]
        assert chunks[-1] == "data: [DONE]"
        assert '"finish_reason": "stop"' in chunks[-2]


def test_unknown_model_is_404():
    with client() as c:
        response = c.post(
            "/v1/chat/completions",
            json={"model": "nope", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 404


def test_api_key_is_enforced():
    with client(api_keys=["secret"]) as c:
        assert c.get("/v1/models").status_code == 401
        assert c.get("/v1/models", headers={"Authorization": "Bearer secret"}).status_code == 200
        assert c.get("/health").status_code == 200
