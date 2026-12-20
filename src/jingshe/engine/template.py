"""Chat templates and prompt construction (basalt-style server responsibilities)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from jinja2.exceptions import SecurityError, TemplateError as JinjaTemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from .base import ChatMessage, LoadedModel


class TemplateError(ValueError):
    pass


class _Template:
    env = ImmutableSandboxedEnvironment(trim_blocks=False, lstrip_blocks=False)

    @staticmethod
    def raise_exception(message: str):
        raise TemplateError(message)

    @classmethod
    def compile(cls, source: str):
        try:
            return cls.env.from_string(source)
        except JinjaTemplateError as exc:
            raise TemplateError(f"invalid chat template: {exc}") from exc

    @classmethod
    def render(cls, template, **context: Any) -> str:
        try:
            return template.render(**context)
        except TemplateError:
            raise
        except (JinjaTemplateError, SecurityError, TypeError, ValueError) as exc:
            raise TemplateError(f"chat template rendering failed: {exc}") from exc


def _content_text(content: Any) -> str:
    """Accept string content or OpenAI content parts; only text parts are supported."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                kind = part.get("type")
                if kind in ("text", "input_text", "output_text"):
                    out.append(str(part.get("text", "")))
                elif kind in ("image", "image_url", "input_image", "audio", "input_audio"):
                    raise TemplateError("multimodal content is not supported by this model")
                else:
                    raise TemplateError(f"unsupported content part type: {kind!r}")
            else:
                raise TemplateError("content parts must be strings or objects")
        return "".join(out)
    raise TemplateError("message content must be a string or a list of content parts")


def normalize_messages(messages: list[Any]) -> list[dict]:
    """Turn ChatMessage or OpenAI/Anthropic-style dicts into template dicts."""
    if not isinstance(messages, list) or not messages:
        raise TemplateError("messages must be a non-empty list")
    result: list[dict] = []
    for index, raw in enumerate(messages):
        if isinstance(raw, ChatMessage):
            raw = {"role": raw.role, "content": raw.content}
        if not isinstance(raw, dict):
            raise TemplateError(f"messages[{index}] must be an object")
        role = raw.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise TemplateError(f"messages[{index}].role is invalid: {role!r}")
        content = _content_text(raw.get("content"))
        item: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            if raw.get("reasoning_content") is not None:
                item["reasoning_content"] = str(raw["reasoning_content"])
            if raw.get("tool_calls"):
                calls = []
                for call in raw["tool_calls"]:
                    fn = call.get("function", call) if isinstance(call, dict) else {}
                    args = fn.get("arguments", "")
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
                    name = fn.get("name", "")
                    if not name:
                        raise TemplateError(f"messages[{index}] tool call is missing function.name")
                    calls.append({"function": {"name": name, "arguments": args}})
                item["tool_calls"] = calls
        if role == "tool":
            item["tool_call_id"] = str(raw.get("tool_call_id") or "")
            if raw.get("name"):
                item["name"] = str(raw["name"])
        if role == "user" and raw.get("name"):
            item["name"] = str(raw["name"])
        result.append(item)
    return result


def render_chat(
    model: LoadedModel,
    messages: list[Any],
    *,
    tools: list[dict] | None = None,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> str:
    """Render conversation messages through the model's Jinja chat template."""
    normalized = normalize_messages(messages)
    template_source = getattr(model, "chat_template", "") or ""
    if template_source:
        tmpl = _Template.compile(template_source)
        return _Template.render(
            tmpl,
            messages=normalized,
            tools=tools or [],
            add_generation_prompt=add_generation_prompt,
            enable_thinking=bool(enable_thinking),
            raise_exception=_Template.raise_exception,
        )
    # Backend-neutral ChatML fallback for models without an embedded template.
    parts: list[str] = []
    for item in normalized:
        if item["role"] == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{item['content']}\n</tool_response><|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{item['role']}\n{item['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    token_ids: list[int]
    enable_thinking: bool
    uses_template: bool = True


def render_and_count(model: LoadedModel, messages: list[Any], **kwargs: Any) -> RenderedPrompt:
    text = render_chat(model, messages, **kwargs)
    if not getattr(model, "tokenizer_capable", False):
        return RenderedPrompt(text=text, token_ids=[], enable_thinking=bool(kwargs.get("enable_thinking", False)))
    try:
        ids = model.tokenize(text)
    except Exception as exc:  # noqa: BLE001
        raise TemplateError(f"tokenizer failed on rendered prompt: {exc}") from exc
    return RenderedPrompt(text=text, token_ids=ids, enable_thinking=bool(kwargs.get("enable_thinking", False)))
