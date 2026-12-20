import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from jingshe.config import ServiceConfig
from jingshe.engine.base import ModelBusyError, ModelPausedError, QueueFullError, QueueTimeoutError
from jingshe.engine.mock import MockModel
from jingshe.engine.parsers import ReasoningSplitter, StopMatcher, ToolCallParser
from jingshe.engine.runtime import ModelGate, Ticket
from jingshe.engine.template import TemplateError, render_chat
from jingshe.server import create_app


def client(**server) -> TestClient:
    config = ServiceConfig.model_validate(
        {"models": [{"model": "models/tiny", "backend": "mock", "alias": "tiny"}], "server": server}
    )
    return TestClient(create_app(config))


def test_stop_matcher_holds_partial_suffix_and_finds_earliest_stop():
    matcher = StopMatcher(["END", "STOP"])
    out = "".join(matcher.feed(piece) for piece in ["hello EN", "D ignored STOP"])
    assert out + matcher.finish() == "hello "
    assert matcher.matched == "END"
    assert matcher.finish() == ""
    near = StopMatcher(["abc"])
    assert near.feed("xab") == "x"
    assert near.finish() == "ab"


def test_reasoning_splitter_handles_fragmented_markers():
    splitter = ReasoningSplitter(True)
    parts = []
    for piece in ["<thi", "nk>\nthink", "ing</th", "ink>\n\nanswer"]:
        parts.extend(splitter.feed(piece))
    parts.extend(splitter.finish())
    assert "".join(text for channel, text in parts if channel == "reasoning") == "thinking"
    assert "".join(text for channel, text in parts if channel == "content") == "answer"
    disabled = ReasoningSplitter(False)
    assert disabled.feed("a") == [("content", "a")]


def test_tool_call_parser_extracts_fragmented_calls_and_keeps_malformed_text():
    parser = ToolCallParser(True)
    events = []
    for piece in ["before <tool", "_call>{\"name\":\"get\",", "\"arguments\":{\"q\":1}}</tool_call> after <tool_call>not-json</tool_call>"]:
        events.extend(parser.feed(piece))
    events.extend(parser.finish())
    assert [kind for kind, _ in events] == ["text", "tool_call", "text", "text"]
    assert events[0][1] == "before "
    assert events[1][1].name == "get"
    assert events[1][1].arguments == '{"q":1}'
    assert events[2][1] == " after "
    assert "<tool_call>not-json</tool_call>" in events[3][1]


def test_render_chat_custom_template_gets_tools_and_thinking():
    model = MockModel("tiny", "cpu", 4096)
    model.chat_template = (
        "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
        "{% if tools %}tools:{{ tools|length }};{% endif %}"
        "{% if enable_thinking %}think;{% endif %}{{ raise_exception('never') if false else '' }}"
    )
    rendered = render_chat(
        model,
        [{"role": "developer", "content": [{"type": "text", "text": "be brief"}]}, {"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "get", "parameters": {}}}],
        enable_thinking=True,
    )
    assert rendered == "system:be brief;user:hi;tools:1;think;"
    with pytest.raises(TemplateError):
        render_chat(model, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])


def test_gate_admission_timeout_full_pause_and_release():
    gate = ModelGate("tiny", max_num_seqs=1, max_queue=1, queue_timeout_ms=80)
    first = gate.acquire(Ticket("one", "tiny"))
    result = {}

    def waiter():
        try:
            gate.acquire(Ticket("two", "tiny"))
        except QueueTimeoutError as exc:
            result["error"] = type(exc).__name__

    thread = threading.Thread(target=waiter)
    thread.start()
    deadline = time.monotonic() + 1
    while gate.gauges()[1] != 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert gate.gauges()[1] == 1
    with pytest.raises(QueueFullError):
        gate.acquire(Ticket("three", "tiny"))
    # The rejected ticket is not counted as waiting.
    assert gate.gauges()[1] == 1
    gate.pause()
    thread.join(timeout=2)
    assert result == {"error": "QueueTimeoutError"}
    first.release()
    snap = gate.snapshot()
    assert snap["active"] == 0 and snap["paused"] is True
    with pytest.raises(ModelPausedError):
        gate.acquire(Ticket("four", "tiny"))
    gate.resume()
    lease = gate.acquire(Ticket("five", "tiny"), timeout_ms=50)
    lease.release()
    assert gate.admitted == 2


def test_chat_sampling_logprobs_usage_and_metrics():
    with client() as c:
        data = c.post(
            "/v1/chat/completions",
            json={
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 200,
                "top_k": 20,
                "min_p": 0.05,
                "repetition_penalty": 1.1,
                "logit_bias": {"32": -1},
                "logprobs": True,
                "top_logprobs": 2,
            },
        ).json()
        assert data["choices"][0]["finish_reason"] == "stop"
        content = data["choices"][0]["logprobs"]["content"]
        assert content and len(content[0]["top_logprobs"]) == 2
        assert data["usage"]["prompt_tokens"] > 0
        metrics = c.get("/metrics").json()
        names = {row["name"] for row in metrics["counters"]}
        assert "jingshe_requests_finished_total" in names
        assert "jingshe_generation_tokens_total" in names
        assert "jingshe_histograms" not in metrics and isinstance(metrics["histograms"], list)
        text = c.get("/metrics", headers={"Accept": "text/plain"}).text
        assert "jingshe_requests_finished_total" in text and "# TYPE" in text


def test_chat_stop_sequence_and_stream_include_usage():
    with client() as c:
        stopped = c.post(
            "/v1/chat/completions",
            json={"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "stop": ["echo"], "max_tokens": 200},
        ).json()
        assert stopped["choices"][0]["finish_reason"] == "stop"
        assert "echo" not in stopped["choices"][0]["message"]["content"]
        body = {
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 200,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        with c.stream("POST", "/v1/chat/completions", json=body) as response:
            lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        payloads = [json.loads(line) for line in lines[:-1]]
        usage = [p for p in payloads if p.get("usage")]
        assert len(usage) == 1 and usage[0]["choices"] == []
        assert payloads[-2]["choices"][0]["finish_reason"] == "stop"


def test_completions_and_anthropic_messages_and_stream():
    with client(api_keys=["secret"]) as c:
        headers = {"x-api-key": "secret"}
        completion = c.post(
            "/v1/completions",
            headers={"Authorization": "Bearer secret"},
            json={"model": "tiny", "prompt": "abc", "max_tokens": 200, "echo": True, "logprobs": 2},
        ).json()
        assert completion["choices"][0]["text"].startswith("abc[mock:tiny]")
        assert completion["choices"][0]["logprobs"]["tokens"]
        counted = c.post(
            "/v1/messages/count_tokens",
            headers=headers,
            json={"model": "tiny", "messages": [{"role": "user", "content": "hello"}]},
        ).json()
        data = c.post(
            "/v1/messages",
            headers=headers,
            json={"model": "tiny", "max_tokens": 200, "messages": [{"role": "user", "content": "hello"}]},
        ).json()
        assert data["type"] == "message"
        assert data["usage"]["input_tokens"] == counted["input_tokens"]
        assert data["content"][0]["type"] == "text" and data["content"][0]["text"]
        assert c.post("/v1/messages", json={"model": "tiny", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}).status_code == 401
        stream_body = {
            "model": "tiny",
            "max_tokens": 200,
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        }
        with c.stream("POST", "/v1/messages", headers=headers, json=stream_body) as response:
            events = [line for line in response.iter_lines() if line.startswith("event: ")]
        assert events[0] == "event: message_start"
        assert events[-1] == "event: message_stop"
        assert "event: content_block_delta" in events


def test_pause_wake_sleep_load_unload_lifecycle():
    with client() as c:
        paused = c.post("/pause", json={"model": "tiny"})
        assert paused.status_code == 200 and paused.json()["paused"] == ["tiny"]
        refused = c.post("/v1/chat/completions", json={"model": "tiny", "messages": [{"role": "user", "content": "hi"}]})
        assert refused.status_code == 503
        assert c.post("/wake", json={"model": "tiny"}).json()["paused"] == ["tiny"]
        asleep = c.post("/sleep", json={"model": "tiny"})
        assert asleep.status_code == 200 and asleep.json()["models"] == ["tiny"]
        assert c.get("/slots").json()["data"][0]["model"] == "tiny"
        blocked = c.post("/load", json={"model": "tiny"})
        assert blocked.status_code == 503
        woken = c.post("/wake", json={"model": "tiny"}).json()
        assert woken["woken"] == ["tiny"]
        assert c.post("/load", json={"model": "tiny"}).status_code == 200
        assert c.post("/unload", json={"model": "tiny"}).json()["models"] == ["tiny"]
        engine = c.app.state.engine
        assert engine.unload("tiny") == []


def test_unload_refuses_busy_slot():
    with client() as c:
        engine = c.app.state.engine
        engine.load("tiny")
        lease = engine.gate("tiny").acquire(Ticket("busy", "tiny"))
        try:
            response = c.post("/unload", json={"model": "tiny"})
            assert response.status_code == 409
        finally:
            lease.release()
        assert c.post("/unload", json={"model": "tiny"}).status_code == 200
