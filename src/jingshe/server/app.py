"""FastAPI service: OpenAI / Anthropic compatible generation, controls and metrics."""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Iterable, Iterator

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..config import ServiceConfig
from ..engine import (
    Engine,
    GenerationResult,
    JingsheError,
    ModelPausedError,
    RequestCancelled,
)
from . import webui
from .generation import (
    Collected,
    Delta,
    OutputAssembler,
    Prepared,
    RequestError,
    RequestObserver,
    ToolCallOut,
    collect,
    finish_reason_for,
    new_ticket,
    prepare_anthropic,
    prepare_chat,
    prepare_completion,
    count_anthropic_tokens,
    resolve_model,
)
from .schemas import (
    ChatCompletionRequest,
    CompletionRequest,
    CountTokensRequest,
    DetokenizeRequest,
    MessagesRequest,
    TokenizeRequest,
    model_list,
)

log = logging.getLogger(__name__)


class ControlRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    unload: bool = False


def _new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:24]}"


def _parse_tool_input(arguments: str) -> dict:
    try:
        value = json.loads(arguments)
    except ValueError:
        return {"raw": arguments}
    return value if isinstance(value, dict) else {"value": value}


def _top_logprobs(prepared: Prepared, item: Delta) -> list[dict]:
    out = []
    for token_id, logprob in item.top_logprobs:
        try:
            token = prepared.model.detokenize([token_id])
        except Exception:  # noqa: BLE001 - ids outside vocabulary stay representable
            token = ""
        out.append({"token": token, "bytes": list(token.encode("utf-8")), "logprob": float(logprob)})
    return out


def _content_logprob(prepared: Prepared, item: Delta) -> dict:
    return {
        "token": item.text,
        "bytes": list(item.text.encode("utf-8")),
        "logprob": float(item.logprob) if item.logprob is not None else 0.0,
        "top_logprobs": _top_logprobs(prepared, item),
    }


def _usage(prepared: Prepared, result: GenerationResult, reasoning_tokens: int = 0) -> dict:
    prompt_tokens = result.prompt_tokens or prepared.prompt_tokens
    completion_tokens = result.completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": result.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
    }


def _timings(result: GenerationResult) -> dict:
    prompt_tokens = result.prompt_tokens
    completion_tokens = result.completion_tokens
    return {
        "prompt_n": prompt_tokens,
        "prompt_ms": result.prefill_ms,
        "prompt_per_second": (prompt_tokens / (result.prefill_ms / 1000.0)) if result.prefill_ms > 0 else 0.0,
        "predicted_n": completion_tokens,
        "predicted_ms": result.decode_ms,
        "predicted_per_second": (completion_tokens / (result.decode_ms / 1000.0)) if result.decode_ms > 0 else 0.0,
        "time_to_first_token_ms": result.ttft_ms,
    }


def _oai_finish_reason(collected: Collected) -> str:
    if collected.calls:
        return "tool_calls"
    if collected.finish_reason == "length":
        return "length"
    return "stop"


def _anthropic_stop_reason(collected: Collected) -> str:
    if collected.matched_stop is not None and collected.finish_reason != "length":
        return "stop_sequence"
    if collected.finish_reason == "length":
        return "max_tokens"
    if collected.calls:
        return "tool_use"
    return "end_turn"


def _acquire(engine: Engine, config: ServiceConfig, prepared: Prepared, wall_start: float):
    ticket = new_ticket(prepared.alias, config.default_priority, prepared.endpoint)
    observer = RequestObserver(engine, prepared, ticket, wall_start)
    gate = engine.gate(prepared.alias)
    try:
        lease = gate.acquire(ticket)
    except BaseException as exc:
        observer.fail(exc)
        raise
    try:
        stream = prepared.model.stream_detailed(prepared.prompt, prepared.params)
    except BaseException as exc:
        lease.release()
        observer.fail(exc)
        raise
    return stream, lease, observer


def _drain(iterator, stream) -> None:
    cancel = getattr(stream, "cancel", None)
    if callable(cancel):
        cancel()
    try:
        for _ in iterator:
            pass
    except Exception:  # noqa: BLE001 - cancellation is best effort
        pass


def create_app(config: ServiceConfig, engine: Engine | None = None) -> FastAPI:
    app = FastAPI(title="jingshe", version="0.1.0")
    app.state.engine = engine or Engine(config)
    app.state.config = config

    if config.server.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(config.server.cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def authorize(request: Request) -> None:
        keys = config.server.api_keys
        if not keys:
            return
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        if not token:
            token = request.headers.get("x-api-key", "").strip()
        if token not in keys:
            raise HTTPException(status_code=401, detail="invalid api key")

    def api_error(status: int, message: str, kind: str, code: str | None, path: str) -> JSONResponse:
        if path.startswith("/v1/messages") or path.startswith("/messages"):
            anthropic_kind = {
                "invalid_request_error": "invalid_request_error",
                "not_found_error": "not_found_error",
                "rate_limit_error": "rate_limit_error",
                "overloaded_error": "overloaded_error",
            }.get(kind, "api_error")
            body = {"type": "error", "error": {"type": anthropic_kind, "message": message}}
            headers = {"Retry-After": "1"} if status in (429, 503) else None
            return JSONResponse(status_code=status, content=body, headers=headers)
        error: dict[str, Any] = {"message": message, "type": kind, "param": None, "code": code}
        headers = {"Retry-After": "1"} if status in (429, 503) else None
        return JSONResponse(status_code=status, content={"error": error}, headers=headers)

    @app.exception_handler(JingsheError)
    async def on_jingshe_error(request: Request, exc: JingsheError) -> JSONResponse:
        status = int(getattr(exc, "status_code", 500))
        kind = str(getattr(exc, "error_type", "server_error"))
        if status == 404:
            kind = "not_found_error"
        if status == 500:
            log.error("request failed: %s", exc)
        return api_error(status, str(exc), kind, getattr(exc, "code", None), request.url.path)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first.get("loc", ()))
        message = f"{loc}: {first.get('msg', 'invalid request')}" if loc else str(first.get("msg", "invalid request"))
        return api_error(400, message, "invalid_request_error", "invalid_body", request.url.path)

    @app.exception_handler(HTTPException)
    async def on_http_error(request: Request, exc: HTTPException) -> JSONResponse:
        kind = "invalid_request_error" if exc.status_code < 500 else "server_error"
        return api_error(exc.status_code, str(exc.detail), kind, None, request.url.path)

    @app.get("/health")
    def health() -> dict:
        """Readiness report; never loads weights."""
        return app.state.engine.health()

    @app.get("/v1/models", dependencies=[Depends(authorize)])
    def models() -> dict:
        return model_list(app.state.engine.names())

    @app.get("/metrics", dependencies=[Depends(authorize)])
    def metrics(request: Request):
        fmt = (request.query_params.get("format") or "").lower()
        accept = request.headers.get("accept", "").lower()
        wants_prom = fmt in ("prometheus", "prom", "openmetrics") or (
            fmt != "json" and ("text/plain" in accept or "application/openmetrics-text" in accept)
        )
        engine: Engine = app.state.engine
        if wants_prom:
            media = "application/openmetrics-text; version=1.0.0; charset=utf-8" if "openmetrics" in accept else "text/plain; version=0.0.4; charset=utf-8"
            return Response(engine.metrics.render_prometheus(engine.gauges()), media_type=media)
        snapshot = engine.metrics.snapshot()
        gauges = engine.gauges()
        snapshot["gauges"] = {
            name: [{"labels": dict(labels), "value": value} for labels, value in samples]
            for name, samples in gauges.items()
        }
        snapshot["health"] = engine.health()
        return snapshot

    @app.get("/slots", dependencies=[Depends(authorize)])
    def slots() -> dict:
        return app.state.engine.slots()

    @app.get("/stats/live", dependencies=[Depends(authorize)])
    def stats_live(window: int = 600) -> dict:
        """Live throughput feed for the console: in-flight rates plus recent finished requests."""
        engine: Engine = app.state.engine
        limit = max(1, min(int(window), 1000))
        return {"now": time.time(), "slots": engine.slots()["data"], "recent": engine.metrics.recent(limit)}

    @app.get("/status", dependencies=[Depends(authorize)])
    @app.get("/v1/status", dependencies=[Depends(authorize)])
    def status() -> dict:
        engine: Engine = app.state.engine
        return {"object": "status", "health": engine.health(), "slots": engine.slots()["data"]}

    @app.post("/v1/chat/completions", dependencies=[Depends(authorize)])
    def chat_completions(body: ChatCompletionRequest):
        engine: Engine = app.state.engine
        wall_start = time.monotonic()
        resolve_model(engine, body.model)
        prepared = prepare_chat(engine, body)
        stream, lease, observer = _acquire(engine, config, prepared, wall_start)
        if body.stream:
            include_usage = bool(body.stream_options and body.stream_options.include_usage)
            return StreamingResponse(
                _chat_sse(prepared, stream, lease, observer, include_usage),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            collected = collect(prepared, stream, observer.progress)
        except BaseException as exc:
            observer.fail(exc)
            raise
        finally:
            lease.release()
        observer.finish(collected.result, collected.finish_reason, collected.reasoning_tokens)
        message: dict[str, Any] = {"role": "assistant", "content": collected.content or (None if collected.calls else "")}
        if prepared.thinking and collected.reasoning:
            message["reasoning_content"] = collected.reasoning
        if collected.calls:
            message["tool_calls"] = [
                {
                    "id": _new_id("call_"),
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in collected.calls
            ]
        choice: dict[str, Any] = {
            "index": 0,
            "message": message,
            "finish_reason": _oai_finish_reason(collected),
        }
        if prepared.params.logprobs:
            choice["logprobs"] = {"content": [_content_logprob(prepared, item) for item in collected.top_logprob_items]}
        return {
            "id": _new_id("chatcmpl-"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": prepared.alias,
            "choices": [choice],
            "usage": _usage(prepared, collected.result, collected.reasoning_tokens),
            "timings": _timings(collected.result),
        }

    @app.post("/v1/completions", dependencies=[Depends(authorize)])
    def completions(body: CompletionRequest):
        engine: Engine = app.state.engine
        wall_start = time.monotonic()
        resolve_model(engine, body.model)
        prepared = prepare_completion(engine, body)
        stream, lease, observer = _acquire(engine, config, prepared, wall_start)
        if body.stream:
            include_usage = bool(body.stream_options and body.stream_options.include_usage)
            return StreamingResponse(
                _completion_sse(prepared, stream, lease, observer, include_usage),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            collected = collect(prepared, stream, observer.progress)
        except BaseException as exc:
            observer.fail(exc)
            raise
        finally:
            lease.release()
        observer.finish(collected.result, collected.finish_reason, collected.reasoning_tokens)
        text = (prepared.echo + collected.content) if prepared.echo else collected.content
        choice = {
            "text": text,
            "index": 0,
            "finish_reason": "length" if collected.finish_reason == "length" else "stop",
        }
        if prepared.params.logprobs:
            tokens: list[str] = []
            token_logprobs: list[float | None] = []
            top: list[dict[str, float]] = []
            offsets: list[int] = []
            position = len(prepared.echo)
            for item in collected.top_logprob_items:
                tokens.append(item.text)
                token_logprobs.append(item.logprob)
                top.append({str(token_id): float(lp) for token_id, lp in item.top_logprobs})
                offsets.append(position)
                position += len(item.text)
            choice["logprobs"] = {
                "tokens": tokens,
                "token_logprobs": token_logprobs,
                "top_logprobs": top if prepared.params.top_logprobs > 0 else [None] * len(tokens),
                "text_offset": offsets,
            }
        else:
            choice["logprobs"] = None
        return {
            "id": _new_id("cmpl-"),
            "object": "text_completion",
            "created": int(time.time()),
            "model": prepared.alias,
            "choices": [choice],
            "usage": _usage(prepared, collected.result, collected.reasoning_tokens),
            "timings": _timings(collected.result),
        }

    @app.post("/v1/messages", dependencies=[Depends(authorize)])
    @app.post("/messages", dependencies=[Depends(authorize)])
    def messages(body: MessagesRequest):
        engine: Engine = app.state.engine
        wall_start = time.monotonic()
        prepared = prepare_anthropic(engine, body)
        stream, lease, observer = _acquire(engine, config, prepared, wall_start)
        if body.stream:
            return StreamingResponse(
                _anthropic_sse(prepared, stream, lease, observer),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            collected = collect(prepared, stream, observer.progress)
        except BaseException as exc:
            observer.fail(exc)
            raise
        finally:
            lease.release()
        observer.finish(collected.result, collected.finish_reason, collected.reasoning_tokens)
        content: list[dict[str, Any]] = []
        if prepared.thinking and collected.reasoning:
            content.append({"type": "thinking", "thinking": collected.reasoning, "signature": ""})
        if collected.content or not collected.calls:
            content.append({"type": "text", "text": collected.content})
        for call in collected.calls:
            content.append({
                "type": "tool_use",
                "id": _new_id("toolu_"),
                "name": call.name,
                "input": _parse_tool_input(call.arguments),
            })
        result = collected.result
        input_tokens = result.prompt_tokens or prepared.prompt_tokens
        usage: dict[str, Any] = {"input_tokens": input_tokens, "output_tokens": result.completion_tokens}
        if result.cached_tokens:
            usage["cache_read_input_tokens"] = result.cached_tokens
        return {
            "id": _new_id("msg_"),
            "type": "message",
            "role": "assistant",
            "model": prepared.alias,
            "content": content,
            "stop_reason": _anthropic_stop_reason(collected),
            "stop_sequence": collected.matched_stop if collected.finish_reason != "length" else None,
            "usage": usage,
        }

    @app.post("/v1/messages/count_tokens", dependencies=[Depends(authorize)])
    @app.post("/messages/count_tokens", dependencies=[Depends(authorize)])
    def count_tokens(body: CountTokensRequest) -> dict:
        try:
            return {"input_tokens": count_anthropic_tokens(app.state.engine, body)}
        except JingsheError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RequestError(str(exc)) from exc

    @app.post("/tokenize", dependencies=[Depends(authorize)])
    @app.post("/v1/tokenize", dependencies=[Depends(authorize)])
    def tokenize(body: TokenizeRequest) -> dict:
        engine: Engine = app.state.engine
        model = resolve_model(engine, body.model)
        try:
            return {"tokens": model.tokenize(body.text)}
        except NotImplementedError as exc:
            raise RequestError(f"model '{body.model}' has no tokenizer") from exc

    @app.post("/detokenize", dependencies=[Depends(authorize)])
    @app.post("/v1/detokenize", dependencies=[Depends(authorize)])
    def detokenize(body: DetokenizeRequest) -> dict:
        engine: Engine = app.state.engine
        model = resolve_model(engine, body.model)
        try:
            return {"content": model.detokenize(body.tokens)}
        except NotImplementedError as exc:
            raise RequestError(f"model '{body.model}' has no tokenizer") from exc

    @app.post("/pause", dependencies=[Depends(authorize)])
    def pause(body: ControlRequest | None = None) -> dict:
        body = body or ControlRequest()
        engine: Engine = app.state.engine
        try:
            paused = engine.pause(body.model)
            if body.unload:
                unloaded = engine.unload(body.model)
            else:
                unloaded = []
        except JingsheError:
            if body.unload and body.model is not None:
                engine.resume(body.model)
            raise
        return {"status": "paused", "model": body.model, "paused": paused, "unloaded": unloaded}

    @app.post("/wake", dependencies=[Depends(authorize)])
    def wake(body: ControlRequest | None = None) -> dict:
        body = body or ControlRequest()
        engine: Engine = app.state.engine
        woken = engine.wake(body.model)
        resumed = engine.resume(body.model)
        return {"status": "awake", "model": body.model, "woken": woken, "paused": resumed}

    @app.post("/sleep", dependencies=[Depends(authorize)])
    def sleep(body: ControlRequest | None = None) -> dict:
        body = body or ControlRequest()
        engine: Engine = app.state.engine
        slept = engine.sleep(body.model)
        return {"status": "asleep", "model": body.model, "models": slept}

    @app.post("/load", dependencies=[Depends(authorize)])
    @app.post("/v1/load", dependencies=[Depends(authorize)])
    @app.post("/models/load", dependencies=[Depends(authorize)])
    def load(body: ControlRequest) -> dict:
        engine: Engine = app.state.engine
        if not body.model:
            raise RequestError("model is required")
        engine.load(body.model)
        return {"status": "loaded", "model": body.model}

    @app.post("/unload", dependencies=[Depends(authorize)])
    @app.post("/v1/unload", dependencies=[Depends(authorize)])
    @app.post("/models/unload", dependencies=[Depends(authorize)])
    def unload(body: ControlRequest | None = None) -> dict:
        body = body or ControlRequest()
        engine: Engine = app.state.engine
        unloaded = engine.unload(body.model)
        return {"status": "unloaded", "model": body.model, "models": unloaded}

    @app.get("/params", dependencies=[Depends(authorize)])
    def params() -> dict:
        """Parameter catalog the console renders its forms from."""
        return webui.catalog()

    @app.get("/config", dependencies=[Depends(authorize)])
    def console_config() -> dict:
        """Running configuration with API keys redacted."""
        return webui.public_config(app.state.config)

    webui.mount(app)
    return app


def _chat_chunk(prepared: Prepared, completion_id: str, created: int, delta: dict, finish: str | None, logprobs: dict | None = None, usage: dict | None = None) -> str:
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": prepared.alias,
        "choices": [{"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish}],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _chat_sse(prepared: Prepared, stream, lease, observer: RequestObserver, include_usage: bool) -> Iterator[str]:
    completion_id = _new_id("chatcmpl-")
    created = int(time.time())
    assembler = OutputAssembler(prepared)
    iterator = iter(stream)
    try:
        yield _chat_chunk(prepared, completion_id, created, {"role": "assistant", "content": ""}, None)
        tool_index = 0
        emitted = 0
        for event in iterator:
            for item in assembler.feed(event):
                emitted += 1
                if isinstance(item, ToolCallOut):
                    delta = {"tool_calls": [{
                        "index": tool_index,
                        "id": _new_id("call_"),
                        "type": "function",
                        "function": {"name": item.call.name, "arguments": item.call.arguments},
                    }]}
                    tool_index += 1
                    yield _chat_chunk(prepared, completion_id, created, delta, None)
                elif item.channel == "reasoning":
                    yield _chat_chunk(prepared, completion_id, created, {"reasoning_content": item.text}, None)
                else:
                    lp = {"content": [_content_logprob(prepared, item)]} if prepared.params.logprobs else None
                    yield _chat_chunk(prepared, completion_id, created, {"content": item.text}, None, lp)
            if emitted:
                observer.progress(emitted)
            if assembler.stopped:
                _drain(iterator, stream)
                break
        if not assembler.stopped:
            for item in assembler.finish():
                if isinstance(item, ToolCallOut):
                    delta = {"tool_calls": [{
                        "index": tool_index,
                        "id": _new_id("call_"),
                        "type": "function",
                        "function": {"name": item.call.name, "arguments": item.call.arguments},
                    }]}
                    tool_index += 1
                    yield _chat_chunk(prepared, completion_id, created, delta, None)
                elif item.channel == "reasoning":
                    yield _chat_chunk(prepared, completion_id, created, {"reasoning_content": item.text}, None)
                else:
                    lp = {"content": [_content_logprob(prepared, item)]} if prepared.params.logprobs else None
                    yield _chat_chunk(prepared, completion_id, created, {"content": item.text}, None, lp)
        result = stream.result
        finish_reason = finish_reason_for(assembler, result)
        tool_calls = tool_index > 0
        oai_reason = "tool_calls" if tool_calls else ("length" if finish_reason == "length" else "stop")
        observer.finish(result, finish_reason, assembler.reasoning_tokens)
        yield _chat_chunk(prepared, completion_id, created, {}, oai_reason)
        if include_usage:
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": prepared.alias,
                "choices": [],
                "usage": _usage(prepared, result, assembler.reasoning_tokens),
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    except GeneratorExit:
        _drain(iterator, stream)
        observer.fail(RequestCancelled("client disconnected"))
        raise
    except Exception as exc:  # noqa: BLE001 - SSE error frame after headers were sent
        observer.fail(exc)
        log.exception("chat stream failed")
        if prepared.endpoint == "messages":
            payload = {"type": "error", "error": {"type": "api_error", "message": str(exc)}}
            yield f"event: error\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        else:
            payload = {"error": {"message": str(exc), "type": getattr(exc, "error_type", "server_error"), "param": None, "code": getattr(exc, "code", None)}}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
    finally:
        if not observer.done:
            observer.fail(RequestCancelled("stream closed"))
        lease.release()


def _completion_chunk(prepared: Prepared, completion_id: str, created: int, text: str, finish: str | None, logprobs: dict | None = None) -> str:
    payload = {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": prepared.alias,
        "choices": [{"text": text, "index": 0, "logprobs": logprobs, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _completion_sse(prepared: Prepared, stream, lease, observer: RequestObserver, include_usage: bool) -> Iterator[str]:
    completion_id = _new_id("cmpl-")
    created = int(time.time())
    assembler = OutputAssembler(prepared)
    iterator = iter(stream)
    try:
        if prepared.echo:
            yield _completion_chunk(prepared, completion_id, created, prepared.echo, None)
        offset = len(prepared.echo)
        emitted = 0
        for event in iterator:
            for item in assembler.feed(event):
                emitted += 1
                if isinstance(item, ToolCallOut) or item.channel != "content":
                    continue
                lp = None
                if prepared.params.logprobs:
                    lp = {
                        "tokens": [item.text],
                        "token_logprobs": [item.logprob],
                        "top_logprobs": [{str(token_id): float(v) for token_id, v in item.top_logprobs} if prepared.params.top_logprobs > 0 else None],
                        "text_offset": [offset],
                    }
                    offset += len(item.text)
                yield _completion_chunk(prepared, completion_id, created, item.text, None, lp)
            if emitted:
                observer.progress(emitted)
            if assembler.stopped:
                _drain(iterator, stream)
                break
        if not assembler.stopped:
            for item in assembler.finish():
                if isinstance(item, ToolCallOut):
                    continue
                if item.channel == "content":
                    lp = None
                    if prepared.params.logprobs:
                        lp = {
                            "tokens": [item.text],
                            "token_logprobs": [item.logprob],
                            "top_logprobs": [{str(token_id): float(v) for token_id, v in item.top_logprobs} if prepared.params.top_logprobs > 0 else None],
                            "text_offset": [offset],
                        }
                        offset += len(item.text)
                    yield _completion_chunk(prepared, completion_id, created, item.text, None, lp)
                elif item.text:
                    yield _completion_chunk(prepared, completion_id, created, item.text, None)
        result = stream.result
        finish_reason = finish_reason_for(assembler, result)
        observer.finish(result, finish_reason, assembler.reasoning_tokens)
        yield _completion_chunk(prepared, completion_id, created, "", "length" if finish_reason == "length" else "stop")
        if include_usage:
            payload = {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": prepared.alias,
                "choices": [],
                "usage": _usage(prepared, result, assembler.reasoning_tokens),
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    except GeneratorExit:
        _drain(iterator, stream)
        observer.fail(RequestCancelled("client disconnected"))
        raise
    except Exception as exc:  # noqa: BLE001
        observer.fail(exc)
        log.exception("completion stream failed")
        payload = {"error": {"message": str(exc), "type": getattr(exc, "error_type", "server_error"), "param": None, "code": getattr(exc, "code", None)}}
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        if not observer.done:
            observer.fail(RequestCancelled("stream closed"))
        lease.release()


def _anthropic_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _anthropic_sse(prepared: Prepared, stream, lease, observer: RequestObserver) -> Iterator[str]:
    message_id = _new_id("msg_")
    assembler = OutputAssembler(prepared)
    iterator = iter(stream)
    block_index = -1
    block_kind: str | None = None
    current_tool = False
    try:
        input_tokens = prepared.prompt_tokens
        start_message = {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": prepared.alias,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        }
        yield _anthropic_event("message_start", {"type": "message_start", "message": start_message})

        def stop_block() -> Iterator[str]:
            nonlocal block_kind, current_tool
            if block_kind is not None:
                yield _anthropic_event("content_block_stop", {"type": "content_block_stop", "index": block_index})
                block_kind = None
                current_tool = False

        def render(item: Delta | ToolCallOut) -> Iterator[str]:
            nonlocal block_index, block_kind, current_tool
            if isinstance(item, ToolCallOut):
                yield from stop_block()
                block_index += 1
                block_kind = "tool_use"
                current_tool = True
                yield _anthropic_event("content_block_start", {
                    "type": "content_block_start",
                    "index": block_index,
                    "content_block": {"type": "tool_use", "id": _new_id("toolu_"), "name": item.call.name, "input": {}},
                })
                yield _anthropic_event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": block_index,
                    "delta": {"type": "input_json_delta", "partial_json": item.call.arguments},
                })
                yield from stop_block()
                return
            assert isinstance(item, Delta)
            wanted = "thinking" if item.channel == "reasoning" else "text"
            if block_kind != wanted:
                yield from stop_block()
                block_index += 1
                block_kind = wanted
                if wanted == "thinking":
                    block = {"type": "thinking", "thinking": ""}
                else:
                    block = {"type": "text", "text": ""}
                yield _anthropic_event("content_block_start", {"type": "content_block_start", "index": block_index, "content_block": block})
            if wanted == "thinking":
                delta = {"type": "thinking_delta", "thinking": item.text}
            else:
                delta = {"type": "text_delta", "text": item.text}
            yield _anthropic_event("content_block_delta", {"type": "content_block_delta", "index": block_index, "delta": delta})

        emitted = 0
        for event in iterator:
            for item in assembler.feed(event):
                emitted += 1
                yield from render(item)
            if emitted:
                observer.progress(emitted)
            if assembler.stopped:
                _drain(iterator, stream)
                break
        if not assembler.stopped:
            for item in assembler.finish():
                yield from render(item)
        yield from stop_block()
        result = stream.result
        finish_reason = finish_reason_for(assembler, result)
        stop_reason = "stop_sequence" if assembler.matched_stop is not None and finish_reason != "length" else (
            "max_tokens" if finish_reason == "length" else ("tool_use" if assembler.tools.calls else "end_turn")
        )
        observer.finish(result, finish_reason, assembler.reasoning_tokens)
        yield _anthropic_event("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": assembler.matched_stop if finish_reason != "length" else None},
            "usage": {"output_tokens": result.completion_tokens},
        })
        yield _anthropic_event("message_stop", {"type": "message_stop"})
    except GeneratorExit:
        _drain(iterator, stream)
        observer.fail(RequestCancelled("client disconnected"))
        raise
    except Exception as exc:  # noqa: BLE001
        observer.fail(exc)
        log.exception("anthropic stream failed")
        payload = {"type": "error", "error": {"type": "api_error", "message": str(exc)}}
        yield _anthropic_event("error", payload)
    finally:
        if not observer.done:
            observer.fail(RequestCancelled("stream closed"))
        lease.release()
