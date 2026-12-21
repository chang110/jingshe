"""Web console support: schema-driven parameter catalog and static asset mounting.

The parameter catalog is introspected from the pydantic request models, so the
browser console can never drift from what the API actually accepts: every field
of every endpoint is described with its type, default and bounds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pydantic.fields import FieldInfo

from ..config import ModelConfig, ServerConfig, ServiceConfig
from .schemas import ChatCompletionRequest, CompletionRequest, MessagesRequest

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Presentation order and grouping; fields missing from a layout stay discoverable
# through the "other" bucket so the catalog can never hide a parameter.
GROUPS: list[dict[str, str]] = [
    {"id": "request", "title": "请求", "description": "端点、流式、停止条件与采样数量"},
    {"id": "sampling", "title": "采样", "description": "温度、核采样、种子与长度上限"},
    {"id": "penalty", "title": "惩罚", "description": "重复、出现与频率惩罚"},
    {"id": "adaptive", "title": "自适应采样", "description": "tfs / typical / top-a / XTC / DynaTemp / smoothing"},
    {"id": "logprobs", "title": "对数概率", "description": "logprobs 与 top_logprobs"},
    {"id": "tools", "title": "工具与结构", "description": "tools / tool_choice / response_format / 模板变量"},
    {"id": "thinking", "title": "推理与思考", "description": "enable_thinking / reasoning_effort"},
    {"id": "anthropic", "title": "Anthropic 专属", "description": "system / stop_sequences / thinking / metadata"},
    {"id": "other", "title": "其它", "description": "未归类字段"},
]

_SHARED_SAMPLING = {
    "sampling": ["max_tokens", "temperature", "top_p", "top_k", "min_p", "seed"],
    "penalty": ["repetition_penalty", "presence_penalty", "frequency_penalty", "penalty_last_n"],
    "adaptive": [
        "tfs",
        "typical",
        "top_a",
        "xtc_probability",
        "xtc_threshold",
        "dynatemp_min",
        "dynatemp_max",
        "dynatemp_exponent",
        "smoothing_factor",
        "smoothing_curve",
    ],
    "logprobs": ["logprobs", "top_logprobs"],
}

ENDPOINTS: list[dict[str, Any]] = [
    {
        "id": "chat",
        "title": "对话补全",
        "path": "/v1/chat/completions",
        "method": "POST",
        "model": "ChatCompletionRequest",
        "layout": {
            "request": ["model", "messages", "stream", "stream_options", "stop", "n"],
            "tools": ["tools", "tool_choice", "parallel_tool_calls", "response_format", "chat_template_kwargs"],
            "thinking": ["enable_thinking", "reasoning_effort"],
            **_SHARED_SAMPLING,
        },
    },
    {
        "id": "completion",
        "title": "文本补全",
        "path": "/v1/completions",
        "method": "POST",
        "model": "CompletionRequest",
        "layout": {
            "request": ["model", "prompt", "echo", "suffix", "stream", "stream_options", "stop", "n", "best_of"],
            **_SHARED_SAMPLING,
        },
    },
    {
        "id": "messages",
        "title": "Anthropic 消息",
        "path": "/v1/messages",
        "method": "POST",
        "model": "MessagesRequest",
        "layout": {
            "request": ["model", "messages", "max_tokens", "stream", "stop", "stop_sequences"],
            "anthropic": ["system", "thinking", "metadata"],
            "tools": ["tools", "tool_choice"],
            **{k: v for k, v in _SHARED_SAMPLING.items() if k != "sampling"},
            "sampling": [f for f in _SHARED_SAMPLING["sampling"] if f != "max_tokens"],
        },
    },
]

_REQUEST_MODELS: dict[str, type[BaseModel]] = {
    "ChatCompletionRequest": ChatCompletionRequest,
    "CompletionRequest": CompletionRequest,
    "MessagesRequest": MessagesRequest,
}

_CONFIG_MODELS: dict[str, type[BaseModel]] = {
    "ModelConfig": ModelConfig,
    "ServerConfig": ServerConfig,
    "ServiceConfig": ServiceConfig,
}


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


def _literal(annotation: Any) -> list[Any] | None:
    if get_origin(annotation) is Literal:
        return list(get_args(annotation))
    return None


def _bounds(field: FieldInfo) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for meta in field.metadata:
        kind = type(meta).__name__
        if kind in ("Ge", "Gt"):
            value = getattr(meta, "ge", None) if kind == "Ge" else getattr(meta, "gt", None)
            key = "min" if kind == "Ge" else "exclusive_min"
        elif kind in ("Le", "Lt"):
            value = getattr(meta, "le", None) if kind == "Le" else getattr(meta, "lt", None)
            key = "max" if kind == "Le" else "exclusive_max"
        else:
            continue
        if value is not None:
            out[key] = _jsonable(value)
        elif kind == "MultipleOf":
            out["multiple_of"] = _jsonable(getattr(meta, "multiple_of", None))
    return out


def _widget(kind: str, bounds: dict[str, Any], enum: list[Any] | None) -> str:
    if enum:
        return "select"
    if kind == "boolean":
        return "switch"
    if kind in ("integer", "number"):
        low, high = bounds.get("min"), bounds.get("max")
        if isinstance(low, (int, float)) and isinstance(high, (int, float)) and 0 < high - low <= 1000:
            return "range"
        return "number"
    if kind == "string":
        return "text"
    return "json"


def _kind(annotation: Any) -> str:
    origin = get_origin(annotation)
    if origin is not None:
        args = [item for item in get_args(annotation) if item is not type(None)]
        if origin is Literal.__class__ or str(origin).startswith("typing.Literal"):
            return "string"
        if origin in (list, set, tuple, frozenset):
            return "array"
        if origin is dict:
            return "object"
        if args:
            kinds = {_kind(item) for item in args}
            if len(kinds) == 1:
                return kinds.pop()
            return "any"
        return "array" if origin in (list, set, tuple, frozenset) else "any"
    if annotation is bool:
        return "boolean"
    if annotation is int:
        return "integer"
    if annotation is float:
        return "number"
    if annotation is str:
        return "string"
    if annotation in (list, dict) or origin in (list, dict, set, tuple):
        return "array" if origin in (list, set, tuple) else "object"
    if annotation is Any or annotation is type(None):
        return "any"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return "object"
    return "any"


def describe(model: type[BaseModel]) -> list[dict[str, Any]]:
    """Describe every field of a pydantic model for the console forms."""
    fields: list[dict[str, Any]] = []
    for name, field in model.model_fields.items():
        annotation = field.annotation
        enum = _literal(annotation)
        kind = "string" if enum else _kind(annotation)
        bounds = {} if enum else _bounds(field)
        required = field.is_required()
        default = None if required else field.get_default(call_default_factory=True)
        fields.append({
            "name": name,
            "kind": kind,
            "type": str(annotation).replace("typing.", ""),
            "default": _jsonable(default),
            "has_default": not required,
            "required": required,
            "nullable": "NoneType" in str(annotation),
            "enum": _jsonable(enum) if enum else None,
            "description": field.description or "",
            "widget": _widget(kind, bounds, enum),
            **bounds,
        })
    return fields


def _config_entries(model: type[BaseModel]) -> list[dict[str, Any]]:
    """Config fields plus their serialization alias, so the console can read /config dumps."""
    entries = []
    for field in describe(model):
        entry = dict(field)
        entry["alias"] = model.model_fields[field["name"]].alias or field["name"]
        entries.append(entry)
    return entries


def catalog() -> dict[str, Any]:
    """Full parameter catalog consumed by the browser console."""
    by_id = {group["id"]: group for group in GROUPS}
    endpoints = []
    for spec in ENDPOINTS:
        described = {item["name"]: item for item in describe(_REQUEST_MODELS[spec["model"]])}
        sections = []
        placed: set[str] = set()
        for group_id, names in spec["layout"].items():
            fields = []
            for name in names:
                field = described.get(name)
                if field is None:
                    continue
                placed.add(name)
                fields.append(field)
            if fields:
                sections.append({"id": group_id, **by_id[group_id], "fields": fields})
        leftovers = [item for name, item in described.items() if name not in placed]
        if leftovers:
            sections.append({"id": "other", **by_id["other"], "fields": leftovers})
        endpoints.append({
            "id": spec["id"],
            "title": spec["title"],
            "path": spec["path"],
            "method": spec["method"],
            "model": spec["model"],
            "sections": sections,
        })
    return {
        "version": 1,
        "groups": GROUPS,
        "endpoints": endpoints,
        "config_models": {name: _config_entries(model) for name, model in _CONFIG_MODELS.items()},
    }


def public_config(config: ServiceConfig) -> dict[str, Any]:
    """Config for the console, with API keys redacted and resolved aliases added."""
    data = config.model_dump(by_alias=True)
    if data.get("server", {}).get("api-keys"):
        data["server"]["api-keys"] = ["***"]
    data["models"] = [
        {**dumped, "name": spec.name} for spec, dumped in zip(config.models, data.get("models", []))
    ]
    return data


def mount(app: FastAPI) -> None:
    """Serve the console at /ui and redirect / to it."""
    if not STATIC_DIR.is_dir():
        return

    @app.get("/", include_in_schema=False)
    def console_root() -> RedirectResponse:
        return RedirectResponse("/ui/")

    @app.get("/ui", include_in_schema=False)
    def console_ui() -> RedirectResponse:
        return RedirectResponse("/ui/")

    app.mount("/ui", StaticFiles(directory=str(STATIC_DIR), html=True), name="console")