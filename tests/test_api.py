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


def test_console_is_served():
    with client() as c:
        assert c.get("/").status_code == 200
        assert "jingshe" in c.get("/ui/").text
        for asset in ("/ui/app.css", "/ui/app.js", "/ui/chat.js", "/ui/params.js"):
            assert c.get(asset).status_code == 200


def test_params_catalog_covers_request_fields():
    with client() as c:
        catalog = c.get("/params").json()
        chat = next(endpoint for endpoint in catalog["endpoints"] if endpoint["id"] == "chat")
        names = {field["name"] for section in chat["sections"] for field in section["fields"]}
        assert {"model", "messages", "temperature", "top_p", "max_tokens", "stop"} <= names
        model = next(field for field in chat["sections"][0]["fields"] if field["name"] == "model")
        assert model["required"] and not model["has_default"]


def test_stats_live_reports_recent_throughput():
    with client() as c:
        assert c.get("/stats/live").json()["recent"] == []
        body = {"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        c.post("/v1/chat/completions", json=body)
        live = c.get("/stats/live").json()
        sample = live["recent"][-1]
        assert sample["model"] == "tiny" and sample["endpoint"] == "chat"
        assert {"id", "slot", "prompt_tokens", "completion_tokens", "decode_tps", "prefill_tps", "wall_ms"} <= set(sample)
        assert sample["id"].startswith("req-") and sample["slot"] >= 0
        assert live["slots"][0]["model"] == "tiny"


def test_stats_live_requires_api_key():
    with client(api_keys=["secret"]) as c:
        assert c.get("/stats/live").status_code == 401
        assert c.get("/stats/live", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_config_endpoint_redacts_api_keys():
    with client(api_keys=["secret"]) as c:
        assert c.get("/config").status_code == 401
        data = c.get("/config", headers={"Authorization": "Bearer secret"}).json()
        assert data["server"]["api-keys"] == ["***"]
        assert data["models"][0]["name"] == "tiny"
