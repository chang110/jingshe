"""Request preparation, output assembly and metric recording shared by all APIs."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

from ..config import ServiceConfig
from ..engine import (
    Engine,
    GenerationParams,
    GenerationResult,
    JingsheError,
    LoadedModel,
    ModelLoadError,
    ModelNotFoundError,
    RequestCancelled,
    TemplateError,
    Ticket,
    render_and_count,
)
from ..engine.parsers import ReasoningSplitter, StopMatcher, ToolCall, ToolCallParser
from .schemas import (
    AnthropicThinking,
    ChatCompletionRequest,
    CompletionRequest,
    MessagesRequest,
    SamplingMixin,
)


class RequestError(JingsheError):
    status_code = 400
    error_type = "invalid_request_error"


@dataclass
class Prepared:
    alias: str
    model: LoadedModel
    prompt: str
    params: GenerationParams
    prompt_tokens: int
    thinking: bool
    tools_enabled: bool
    stops: list[str]
    echo: str = ""
    endpoint: str = "chat"
    extra: dict[str, Any] = field(default_factory=dict)


def resolve_model(engine: Engine, alias: str) -> LoadedModel:
    return engine.get(alias)


def _validate_windows(stops: Iterable[str]) -> list[str]:
    cleaned = [s for s in stops if isinstance(s, str) and s]
    if len(cleaned) > 4:
        raise RequestError("at most 4 stop sequences are supported")
    return cleaned


def _sampling_params(body: SamplingMixin, max_tokens: int, stops: list[str], *, top_n_override: int | None = None) -> GenerationParams:
    if not (0.0 <= body.temperature <= 5.0):
        raise RequestError("temperature must be between 0 and 5")
    if not (0.0 <= body.top_p <= 1.0):
        raise RequestError("top_p must be between 0 and 1")
    advanced = (
        body.top_a > 0
        or body.tfs > 0
        or body.typical > 0
        or body.xtc_probability > 0
        or body.dynatemp_max > 0
        or body.dynatemp_min > 0
        or body.smoothing_factor > 0
    )
    if advanced and not (1 <= body.top_k <= 64):
        raise RequestError(
            "optional samplers (top_a, tfs, typical, XTC, dynatemp, smoothing) require top_k between 1 and 64"
        )
    if body.dynatemp_min > 0 and body.dynatemp_max <= 0:
        raise RequestError("dynatemp_max must be greater than 0 when dynatemp_min is set")
    if body.dynatemp_max > 0 and body.dynatemp_min > body.dynatemp_max:
        raise RequestError("dynatemp_min must not exceed dynatemp_max")
    if body.logit_bias:
        bias: dict[int, float] = {}
        for key, value in body.logit_bias.items():
            try:
                token = int(key)
            except (TypeError, ValueError) as exc:
                raise RequestError(f"logit_bias key {key!r} is not a token id") from exc
            if token < 0 or token > 0xFFFFFFFF:
                raise RequestError(f"logit_bias token id out of range: {key}")
            if not (-100.0 <= value <= 100.0):
                raise RequestError("logit_bias values must be between -100 and 100")
            bias[token] = float(value)
    else:
        bias = {}

    if top_n_override is not None:
        want_logprobs = top_n_override > 0
        top_n = top_n_override
    else:
        raw_lp = body.logprobs
        want_logprobs = bool(raw_lp)
        top_n = body.top_logprobs
        if top_n > 0 and not want_logprobs:
            raise RequestError("top_logprobs requires logprobs to be enabled")
        if isinstance(raw_lp, int) and not isinstance(raw_lp, bool) and raw_lp > 0:
            top_n = max(top_n, min(raw_lp, 20))
    if top_n > 20:
        raise RequestError("top_logprobs must be at most 20")
    return GenerationParams(
        max_tokens=max_tokens,
        temperature=float(body.temperature),
        top_p=float(body.top_p),
        stop=tuple(stops),
        top_k=int(body.top_k),
        min_p=float(body.min_p),
        repetition_penalty=float(body.repetition_penalty),
        presence_penalty=float(body.presence_penalty),
        frequency_penalty=float(body.frequency_penalty),
        penalty_last_n=int(body.penalty_last_n),
        seed=int(body.seed) if body.seed is not None else -1,
        logit_bias=bias,
        tfs=float(body.tfs),
        typical=float(body.typical),
        top_a=float(body.top_a),
        xtc_probability=float(body.xtc_probability),
        xtc_threshold=float(body.xtc_threshold),
        dynatemp_min=float(body.dynatemp_min),
        dynatemp_max=float(body.dynatemp_max),
        dynatemp_exponent=float(body.dynatemp_exponent),
        smoothing_factor=float(body.smoothing_factor),
        smoothing_curve=float(body.smoothing_curve),
        logprobs=want_logprobs,
        top_logprobs=top_n if want_logprobs else 0,
    )


def _render(model: LoadedModel, messages: list[Any], tools: list[dict] | None, thinking: bool) -> tuple[str, int]:
    try:
        rendered = render_and_count(model, messages, tools=tools, enable_thinking=thinking)
    except TemplateError as exc:
        raise RequestError(str(exc)) from exc
    if not getattr(model, "tokenizer_capable", False):
        return rendered.text, len(rendered.text)
    return rendered.text, len(rendered.token_ids)


def _thinking_for_chat(model: LoadedModel, body: ChatCompletionRequest) -> bool:
    if not getattr(model, "thinking_capable", False):
        return False
    explicit = body.enable_thinking
    if explicit is None and body.chat_template_kwargs and "enable_thinking" in body.chat_template_kwargs:
        explicit = bool(body.chat_template_kwargs["enable_thinking"])
    if explicit is not None:
        return bool(explicit)
    effort = body.reasoning_effort
    if effort is None or effort == "none":
        return False
    if effort not in ("low", "medium", "high", "xhigh", "max"):
        raise RequestError(f"invalid reasoning_effort: {effort!r}")
    return True


def _openai_tools(body: ChatCompletionRequest) -> tuple[list[dict] | None, bool]:
    if not body.tools:
        return None, False
    choice = body.tool_choice
    if choice == "none":
        return None, False
    if isinstance(choice, str) and choice not in ("auto",):
        raise RequestError(f"tool_choice {choice!r} is not supported; use 'auto' or 'none'")
    if isinstance(choice, dict):
        raise RequestError("forced tool_choice is not supported; use 'auto' or 'none'")
    if choice is not None and not isinstance(choice, str):
        raise RequestError("invalid tool_choice")
    tools = []
    for index, tool in enumerate(body.tools):
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise RequestError(f"tools[{index}] must be a function tool with a name")
        tools.append(tool)
    return tools, True


def prepare_chat(engine: Engine, body: ChatCompletionRequest) -> Prepared:
    if body.n != 1:
        raise RequestError("only n=1 is supported")
    if body.response_format is not None and body.response_format.get("type", "text") != "text":
        raise RequestError("response_format json_object/json_schema is not supported")
    model = resolve_model(engine, body.model)
    stops = _validate_windows(body.stop_list())
    max_tokens = body.max_completion_tokens or body.max_tokens or 1024
    params = _sampling_params(body, max_tokens, stops)
    thinking = _thinking_for_chat(model, body)
    tools, tools_enabled = _openai_tools(body)
    prompt, prompt_tokens = _render(model, body.messages, tools, thinking)
    return Prepared(
        alias=body.model,
        model=model,
        prompt=prompt,
        params=params,
        prompt_tokens=prompt_tokens,
        thinking=thinking,
        tools_enabled=tools_enabled,
        stops=stops,
        endpoint="chat",
        extra={"stream_include_usage": bool(body.stream_options and body.stream_options.include_usage)},
    )


def prepare_completion(engine: Engine, body: CompletionRequest) -> Prepared:
    if body.n != 1:
        raise RequestError("only n=1 is supported")
    if body.best_of not in (None, 1):
        raise RequestError("best_of > 1 is not supported")
    if body.suffix:
        raise RequestError("suffix insertion is not supported")
    model = resolve_model(engine, body.model)
    stops = _validate_windows(body.stop_list())
    raw_lp = body.logprobs
    if isinstance(raw_lp, bool):
        top_n = body.top_logprobs if raw_lp else 0
    elif isinstance(raw_lp, int):
        if raw_lp < 0 or raw_lp > 20:
            raise RequestError("logprobs must be between 0 and 20")
        top_n = max(raw_lp, body.top_logprobs) if raw_lp > 0 else 0
    else:
        top_n = 0
    params = _sampling_params(body, body.max_tokens or 1024, stops, top_n_override=top_n)
    return Prepared(
        alias=body.model,
        model=model,
        prompt=body.prompt,
        params=params,
        prompt_tokens=len(body.prompt) if not getattr(model, "tokenizer_capable", False) else _count_raw(model, body.prompt),
        thinking=False,
        tools_enabled=False,
        stops=stops,
        echo=body.prompt if body.echo else "",
        endpoint="completions",
        extra={"stream_include_usage": bool(body.stream_options and body.stream_options.include_usage)},
    )


def _count_raw(model: LoadedModel, prompt: str) -> int:
    try:
        return len(model.tokenize(prompt))
    except Exception as exc:  # noqa: BLE001
        raise RequestError(f"tokenizer failed: {exc}") from exc


def _anthropic_system(system: Any) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                raise RequestError("system blocks must have type 'text'")
        return "\n".join(parts)
    raise RequestError("system must be a string or a list of text blocks")


def convert_anthropic_messages(body: MessagesRequest) -> list[dict]:
    """Map Anthropic block content (tool_use/tool_result/thinking) to template dicts."""
    result: list[dict] = []
    system = _anthropic_system(body.system)
    if system:
        result.append({"role": "system", "content": system})
    for index, message in enumerate(body.messages):
        if not isinstance(message, dict):
            raise RequestError(f"messages[{index}] must be an object")
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise RequestError(f"messages[{index}].content must be a string or list of blocks")
        if role == "assistant":
            texts: list[str] = []
            thinking: list[str] = []
            calls: list[dict] = []
            for block in content:
                if not isinstance(block, dict):
                    raise RequestError("content blocks must be objects")
                kind = block.get("type")
                if kind == "text":
                    texts.append(str(block.get("text", "")))
                elif kind in ("thinking", "redacted_thinking"):
                    if block.get("thinking"):
                        thinking.append(str(block["thinking"]))
                elif kind == "tool_use":
                    name = block.get("name")
                    if not isinstance(name, str) or not name:
                        raise RequestError(f"messages[{index}] tool_use is missing name")
                    args = block.get("input", {})
                    calls.append({
                        "id": str(block.get("id") or ""),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, separators=(",", ":")),
                        },
                    })
                else:
                    raise RequestError(f"unsupported assistant content block type: {kind!r}")
            item: dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
            if thinking:
                item["reasoning_content"] = "".join(thinking)
            if calls:
                item["tool_calls"] = calls
            result.append(item)
        elif role == "user":
            texts = []
            user_tools: list[dict] = []
            for block in content:
                if not isinstance(block, dict):
                    raise RequestError("content blocks must be objects")
                kind = block.get("type")
                if kind == "text":
                    texts.append(str(block.get("text", "")))
                elif kind == "tool_result":
                    inner = block.get("content", "")
                    if isinstance(inner, list):
                        inner_text = "".join(str(p.get("text", "")) for p in inner if isinstance(p, dict) and p.get("type") == "text")
                    elif isinstance(inner, str):
                        inner_text = inner
                    else:
                        inner_text = json.dumps(inner, ensure_ascii=False)
                    user_tools.append({
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id") or ""),
                        "content": inner_text,
                    })
                elif kind in ("image", "document", "image_url"):
                    raise RequestError("multimodal content is not supported by this model")
                else:
                    raise RequestError(f"unsupported user content block type: {kind!r}")
            result.extend(user_tools)
            if texts or not user_tools:
                result.append({"role": "user", "content": "".join(texts)})
        else:
            raise RequestError(f"messages[{index}].role is invalid: {role!r}")
    return result


def _anthropic_tools(body: MessagesRequest) -> tuple[list[dict] | None, bool]:
    if not body.tools:
        return None, False
    choice = body.tool_choice
    if choice is not None:
        if choice.type == "none":
            return None, False
        if choice.type in ("any", "tool"):
            raise RequestError(f"tool_choice type {choice.type!r} is not supported; use 'auto' or omit")
    tools = []
    for index, tool in enumerate(body.tools):
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not tool["name"]:
            raise RequestError(f"tools[{index}] must have a name")
        tools.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": str(tool.get("description", "")),
                "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
            },
        })
    return tools, True


def prepare_anthropic(engine: Engine, body: MessagesRequest) -> Prepared:
    model = resolve_model(engine, body.model)
    stops = _validate_windows(body.stop_list())
    params = _sampling_params(body, body.max_tokens, stops)
    thinking = bool(body.thinking and body.thinking.type == "enabled" and getattr(model, "thinking_capable", False))
    if body.thinking and body.thinking.type == "enabled":
        if body.thinking.budget_tokens is not None and body.thinking.budget_tokens >= body.max_tokens:
            raise RequestError("thinking.budget_tokens must be less than max_tokens")
        if not getattr(model, "thinking_capable", False):
            raise RequestError(f"model '{body.model}' does not support thinking")
    tools, tools_enabled = _anthropic_tools(body)
    messages = convert_anthropic_messages(body)
    prompt, prompt_tokens = _render(model, messages, tools, thinking)
    return Prepared(
        alias=body.model,
        model=model,
        prompt=prompt,
        params=params,
        prompt_tokens=prompt_tokens,
        thinking=thinking,
        tools_enabled=tools_enabled,
        stops=stops,
        endpoint="messages",
    )


def count_anthropic_tokens(engine: Engine, body) -> int:
    model = resolve_model(engine, body.model)
    thinking = bool(body.thinking and body.thinking.type == "enabled" and getattr(model, "thinking_capable", False))
    tools, _ = _anthropic_tools(body)
    messages = convert_anthropic_messages(body)
    _, count = _render(model, messages, tools, thinking)
    return count


@dataclass
class Delta:
    channel: str  # reasoning | content
    text: str
    event_id: int | None = None
    logprob: float | None = None
    top_logprobs: tuple[tuple[int, float], ...] = ()


@dataclass
class ToolCallOut:
    call: ToolCall


class OutputAssembler:
    """Stop matching -> reasoning extraction -> tool-call extraction."""

    def __init__(self, prepared: Prepared):
        self.prepared = prepared
        self.stops = StopMatcher(prepared.stops)
        self.reasoning = ReasoningSplitter(prepared.thinking)
        self.tools = ToolCallParser(prepared.tools_enabled)
        self.reasoning_tokens = 0

    @property
    def stopped(self) -> bool:
        return self.stops.stopped

    @property
    def matched_stop(self) -> str | None:
        return self.stops.matched

    def _content(self, text: str, event) -> list[Delta | ToolCallOut]:
        out: list[Delta | ToolCallOut] = []
        for kind, payload in self.tools.feed(text):
            if kind == "text":
                if payload:
                    out.append(self._delta("content", str(payload), event))
            else:
                out.append(ToolCallOut(payload))  # type: ignore[arg-type]
        return out

    def _delta(self, channel: str, text: str, event) -> Delta:
        return Delta(
            channel=channel,
            text=text,
            event_id=event.id if event is not None else None,
            logprob=event.logprob if event is not None else None,
            top_logprobs=event.top_logprobs if event is not None else (),
        )

    def _process(self, text: str, event) -> list[Delta | ToolCallOut]:
        out: list[Delta | ToolCallOut] = []
        if not text:
            return out
        reasoning_seen = False
        for channel, piece in self.reasoning.feed(text):
            if not piece:
                continue
            if channel == "reasoning":
                reasoning_seen = True
                out.append(self._delta("reasoning", piece, event))
            else:
                out.extend(self._content(piece, event))
        if reasoning_seen and event is not None:
            self.reasoning_tokens += 1
        return out

    def feed(self, event) -> list[Delta | ToolCallOut]:
        safe = self.stops.feed(event.text)
        return self._process(safe, event)

    def finish(self) -> list[Delta | ToolCallOut]:
        # A suffix held back because it looked like the start of a stop
        # sequence is ordinary output once generation ends without a match.
        out: list[Delta | ToolCallOut] = self._process(self.stops.finish(), None)
        for channel, piece in self.reasoning.finish():
            if not piece:
                continue
            if channel == "reasoning":
                out.append(self._delta("reasoning", piece, None))
            else:
                out.extend(self._content(piece, None))
        for kind, payload in self.tools.finish():
            if kind == "text":
                if payload:
                    out.append(Delta(channel="content", text=str(payload)))
            else:
                out.append(ToolCallOut(payload))  # type: ignore[arg-type]
        return out


@dataclass
class Collected:
    content: str = ""
    reasoning: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    result: GenerationResult = field(default_factory=GenerationResult)
    finish_reason: str = "stop"
    matched_stop: str | None = None
    reasoning_tokens: int = 0
    top_logprob_items: list[Delta] = field(default_factory=list)


def _cancel_and_drain(iterator, stream) -> None:
    cancel = getattr(stream, "cancel", None)
    if callable(cancel):
        cancel()
    try:
        for _ in iterator:
            pass
    except Exception:  # noqa: BLE001 - cancellation result is best effort
        pass


def finish_reason_for(assembler: OutputAssembler, result: GenerationResult) -> str:
    if assembler.matched_stop is not None:
        return "stop"
    if result.finish_reason in ("length", "stop", "cancelled", "error"):
        return result.finish_reason
    return "stop"


def collect(prepared: Prepared, stream, progress=None) -> Collected:
    assembler = OutputAssembler(prepared)
    collected = Collected()
    content: list[str] = []
    reasoning: list[str] = []
    saw_tokens = False
    emitted = 0
    iterator = iter(stream)
    for event in iterator:
        saw_tokens = True
        for item in assembler.feed(event):
            emitted += 1
            if isinstance(item, ToolCallOut):
                collected.calls.append(item.call)
            elif item.channel == "reasoning":
                reasoning.append(item.text)
            else:
                content.append(item.text)
                if prepared.params.logprobs:
                    collected.top_logprob_items.append(item)
        if progress is not None and emitted:
            progress(emitted)
        if assembler.stopped:
            _cancel_and_drain(iterator, stream)
            break
    if not assembler.stopped:
        for item in assembler.finish():
            if isinstance(item, ToolCallOut):
                collected.calls.append(item.call)
            elif item.channel == "reasoning":
                reasoning.append(item.text)
            else:
                content.append(item.text)
                if prepared.params.logprobs:
                    collected.top_logprob_items.append(item)
    collected.content = "".join(content)
    collected.reasoning = "".join(reasoning)
    collected.result = getattr(stream, "result", GenerationResult())
    collected.finish_reason = finish_reason_for(assembler, collected.result)
    collected.matched_stop = assembler.matched_stop
    collected.reasoning_tokens = assembler.reasoning_tokens
    return collected


def iter_output(prepared: Prepared, stream, progress=None) -> Iterator[tuple[Delta | ToolCallOut, Any]]:
    """Yield (output item, stream) lazily; final result stays on ``stream.result``."""
    assembler = OutputAssembler(prepared)
    iterator = iter(stream)
    emitted = 0
    for event in iterator:
        for item in assembler.feed(event):
            emitted += 1
            yield item, stream
        if progress is not None and emitted:
            progress(emitted)
        if assembler.stopped:
            _cancel_and_drain(iterator, stream)
            break
    if not assembler.stopped:
        for item in assembler.finish():
            yield item, stream


class RequestObserver:
    """Records basalt-style latency/token metrics once a request finishes."""

    def __init__(self, engine: Engine, prepared: Prepared, ticket: Ticket, wall_start: float):
        self.engine = engine
        self.prepared = prepared
        self.ticket = ticket
        self.wall_start = wall_start
        self.done = False

    def progress(self, emitted: int) -> None:
        """Publish live token counts so the console can chart in-flight throughput."""
        if emitted > self.ticket.completion_tokens:
            now = time.monotonic()
            self.ticket.completion_tokens = emitted
            self.ticket.last_token_at = now
            if self.ticket.first_token_at is None:
                self.ticket.first_token_at = now

    def finish(self, result: GenerationResult, finish_reason: str, reasoning_tokens: int = 0) -> None:
        if self.done:
            return
        self.done = True
        m = self.engine.metrics
        alias = self.prepared.alias
        now = time.monotonic()
        started = self.ticket.started_at if self.ticket.started_at is not None else now
        queue_s = max(0.0, started - self.ticket.enqueued_at)
        wall_s = max(0.0, now - self.wall_start)
        prompt_tokens = result.prompt_tokens or self.prepared.prompt_tokens
        gen_tokens = result.completion_tokens
        m.inc("jingshe_requests_finished_total", 1, model_name=alias, finished_reason=finish_reason)
        m.inc("jingshe_prompt_tokens_total", prompt_tokens, model_name=alias)
        m.inc("jingshe_generation_tokens_total", gen_tokens, model_name=alias)
        if reasoning_tokens:
            m.inc("jingshe_reasoning_tokens_total", reasoning_tokens, model_name=alias)
        m.observe("jingshe_request_queue_time_seconds", queue_s, model_name=alias)
        m.observe("jingshe_request_duration_seconds", wall_s, model_name=alias)
        if result.ttft_ms > 0:
            m.observe("jingshe_time_to_first_token_seconds", result.ttft_ms / 1000.0, model_name=alias)
        if result.prefill_ms > 0:
            m.observe("jingshe_prefill_seconds", result.prefill_ms / 1000.0, model_name=alias)
            m.observe("jingshe_prefill_tokens_per_second", prompt_tokens / (result.prefill_ms / 1000.0), model_name=alias)
        if result.decode_ms > 0:
            decode_s = result.decode_ms / 1000.0
            m.observe("jingshe_decode_seconds", decode_s, model_name=alias)
            if gen_tokens > 1:
                m.observe("jingshe_time_per_output_token_seconds", decode_s / (gen_tokens - 1), model_name=alias)
            if gen_tokens > 0:
                m.observe("jingshe_decode_tokens_per_second", gen_tokens / decode_s, model_name=alias)
        m.record_recent({
            "ts": time.time(),
            "id": self.ticket.request_id,
            "slot": self.ticket.slot,
            "model": alias,
            "endpoint": self.prepared.endpoint,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": gen_tokens,
            "cached_tokens": result.cached_tokens,
            "prefill_ms": result.prefill_ms,
            "decode_ms": result.decode_ms,
            "ttft_ms": result.ttft_ms,
            "wall_ms": wall_s * 1000.0,
            "finish_reason": finish_reason,
            "decode_tps": round(gen_tokens / (result.decode_ms / 1000.0), 2) if result.decode_ms > 0 and gen_tokens > 0 else 0.0,
            "prefill_tps": round(prompt_tokens / (result.prefill_ms / 1000.0), 2) if result.prefill_ms > 0 else 0.0,
        })

    def fail(self, exc: BaseException) -> None:
        if self.done:
            return
        self.done = True
        m = self.engine.metrics
        alias = self.prepared.alias if self.prepared is not None else ""
        reason = "cancelled" if isinstance(exc, RequestCancelled) else "error"
        m.inc("jingshe_requests_finished_total", 1, model_name=alias, finished_reason=reason)
        m.inc("jingshe_request_errors_total", 1, model_name=alias, error_type=type(exc).__name__)


def new_ticket(alias: str, priority: int = 0, endpoint: str = "") -> Ticket:
    return Ticket(request_id=f"req-{uuid.uuid4().hex[:24]}", model=alias, priority=priority, endpoint=endpoint)
