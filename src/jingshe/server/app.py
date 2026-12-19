"""FastAPI app: OpenAI-compatible chat endpoints over the engine registry."""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Iterator

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..config import ServiceConfig
from ..engine import ChatMessage, Engine, GenerationParams, JingsheError, ModelLoadError, ModelNotFoundError
from .schemas import ChatCompletionRequest, model_list

log = logging.getLogger(__name__)


def create_app(config: ServiceConfig, engine: Engine | None = None) -> FastAPI:
    app = FastAPI(title="jingshe", version="0.1.0")
    app.state.engine = engine or Engine(config)
    app.state.config = config

    def authorize(request: Request) -> None:
        keys = config.server.api_keys
        if not keys:
            return
        token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if token not in keys:
            raise HTTPException(status_code=401, detail="invalid api key")

    @app.get("/health")
    def health() -> dict:
        """Readiness report; never loads weights."""
        return app.state.engine.health()

    @app.get("/v1/models", dependencies=[Depends(authorize)])
    def models() -> dict:
        return model_list(app.state.engine.names())

    @app.post("/v1/chat/completions", dependencies=[Depends(authorize)])
    def chat_completions(body: ChatCompletionRequest):
        engine: Engine = app.state.engine
        try:
            model = engine.get(body.model)
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ModelLoadError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        messages = [ChatMessage(role=m.get("role", "user"), content=m.get("content", "")) for m in body.messages]
        params = GenerationParams(
            max_tokens=body.max_tokens or 256,
            temperature=body.temperature,
            top_p=body.top_p,
            stop=body.stop_list(),
        )

        if body.stream:
            return StreamingResponse(_stream(model, messages, params, body.model), media_type="text/event-stream")

        text = model.chat(messages, params)
        return {
            "id": _completion_id(),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": len(text.split()), "total_tokens": len(text.split())},
        }

    @app.exception_handler(JingsheError)
    async def on_jingshe_error(_request: Request, exc: JingsheError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"error": {"message": str(exc), "type": "server_error"}})

    return app


def _completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def _chunk(completion_id: str, created: int, alias: str, delta: dict, finish: str | None) -> str:
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": alias,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _stream(model, messages: list[ChatMessage], params: GenerationParams, alias: str) -> Iterator[str]:
    completion_id = _completion_id()
    created = int(time.time())
    prompt = "\n".join(f"{m.role}: {m.content}" for m in messages)

    def run() -> Iterator[str]:
        try:
            for piece in model.stream(prompt, params):
                yield _chunk(completion_id, created, alias, {"content": piece}, None)
            yield _chunk(completion_id, created, alias, {}, "stop")
        except JingsheError as exc:
            log.exception("stream failed")
            yield f"data: {json.dumps({'error': {'message': str(exc), 'type': 'server_error'}})}\n\n"
        yield "data: [DONE]\n\n"

    return run()