"""Incremental output parsers: stop sequences, reasoning channels, Qwen tool calls."""

from __future__ import annotations

import json
from dataclasses import dataclass, field


class StopMatcher:
    """Buffers only a suffix that could still become a stop string.

    Emits ``(text, matched_stop)``; matched_stop is set once a stop is found and
    all later input is ignored. Stop strings themselves are never emitted.
    """

    def __init__(self, stops: list[str] | tuple[str, ...]):
        self.stops = [s for s in stops if s]
        self.buf = ""
        self.stopped = False
        self.matched: str | None = None

    def feed(self, text: str) -> str:
        if self.stopped or not self.stops:
            return text
        self.buf += text
        hits = [(self.buf.find(stop), stop) for stop in self.stops if stop in self.buf]
        if hits:
            index, stop = min(hits, key=lambda item: item[0])
            out = self.buf[:index]
            self.matched = stop
            self.stopped = True
            self.buf = ""
            return out
        keep = 0
        for stop in self.stops:
            for k in range(min(len(stop) - 1, len(self.buf)), keep, -1):
                if stop.startswith(self.buf[-k:]):
                    keep = k
                    break
        cut = len(self.buf) - keep
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return out

    def finish(self) -> str:
        if self.stopped:
            self.buf = ""
            return ""
        out, self.buf = self.buf, ""
        return out


class ReasoningSplitter:
    """Separates Qwen-style thinking from answer text with marker-safe buffering."""

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.state = "prefix" if enabled else "content"
        self.buf = ""
        self.first_reasoning = True
        self.first_content = True

    def _emit_reasoning(self, text: str, out: list[tuple[str, str]]) -> None:
        if self.first_reasoning:
            if text.startswith("\r\n"):
                text = text[2:]
            elif text.startswith("\n"):
                text = text[1:]
            if not text:
                return
            self.first_reasoning = False
        if text:
            out.append(("reasoning", text))

    def _emit_content(self, text: str, out: list[tuple[str, str]]) -> None:
        if text:
            out.append(("content", text))

    def feed(self, text: str) -> list[tuple[str, str]]:
        if not self.enabled:
            return [("content", text)] if text else []
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf and self.state != "content":
            if self.state == "prefix":
                if self.buf.startswith(self.OPEN):
                    self.buf = self.buf[len(self.OPEN) :]
                    self.state = "reasoning"
                    continue
                if self.OPEN.startswith(self.buf):
                    break
                # No opening marker: treat everything before an optional close as reasoning.
                self.state = "reasoning"
                continue
            if self.state == "reasoning":
                index = self.buf.find(self.CLOSE)
                if index >= 0:
                    self._emit_reasoning(self.buf[:index], out)
                    self.buf = self.buf[index + len(self.CLOSE) :]
                    self.state = "after_close"
                    continue
                keep = 0
                for k in range(min(len(self.CLOSE) - 1, len(self.buf)), 0, -1):
                    if self.CLOSE.startswith(self.buf[-k:]):
                        keep = k
                        break
                cut = len(self.buf) - keep
                if cut > 0:
                    self._emit_reasoning(self.buf[:cut], out)
                    self.buf = self.buf[cut:]
                break
            if self.state == "after_close":
                self.buf = self.buf.lstrip("\r\n")
                if not self.buf:
                    break
                self.state = "content"
                self._emit_content(self.buf, out)
                self.buf = ""
        if self.state == "content" and self.buf:
            self._emit_content(self.buf, out)
            self.buf = ""
        return out

    def finish(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if not self.enabled or not self.buf:
            self.buf = ""
            return out
        if self.state in ("prefix", "reasoning"):
            self._emit_reasoning(self.buf, out)
            if not out:
                self._emit_content(self.buf, out)
        elif self.state == "content":
            self._emit_content(self.buf, out)
        self.buf = ""
        return out


@dataclass
class ToolCall:
    name: str
    arguments: str


@dataclass
class ToolCallParser:
    """Extracts Qwen ``<tool_call>{JSON}</tool_call>`` blocks from content.

    Events: ("text", str) or ("tool_call", ToolCall). A malformed block is
    preserved as ordinary text rather than silently dropped.
    """

    enabled: bool = True
    buf: str = ""
    inside: bool = False
    OPEN = "<tool_call>"
    CLOSE = "</tool_call>"
    calls: list[ToolCall] = field(default_factory=list)

    @staticmethod
    def _parse(raw: str) -> ToolCall | None:
        body = raw.strip()
        if body.startswith("```"):
            lines = body.splitlines()
            if len(lines) >= 2:
                body = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
        try:
            obj = json.loads(body)
        except ValueError:
            return None
        if not isinstance(obj, dict):
            return None
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            return None
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args_obj = json.loads(args)
                arguments = json.dumps(args_obj, ensure_ascii=False, separators=(",", ":"))
            except ValueError:
                arguments = args
        elif isinstance(args, dict):
            arguments = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        else:
            return None
        return ToolCall(name=name, arguments=arguments)

    def feed(self, text: str) -> list[tuple[str, object]]:
        if not self.enabled:
            return [("text", text)] if text else []
        self.buf += text
        events: list[tuple[str, object]] = []
        while self.buf:
            if not self.inside:
                index = self.buf.find(self.OPEN)
                if index >= 0:
                    if index:
                        events.append(("text", self.buf[:index]))
                    self.buf = self.buf[index + len(self.OPEN) :]
                    self.inside = True
                    continue
                keep = 0
                for k in range(min(len(self.OPEN) - 1, len(self.buf)), 0, -1):
                    if self.OPEN.startswith(self.buf[-k:]):
                        keep = k
                        break
                cut = len(self.buf) - keep
                if cut:
                    events.append(("text", self.buf[:cut]))
                    self.buf = self.buf[cut:]
                break
            index = self.buf.find(self.CLOSE)
            if index < 0:
                break
            raw = self.buf[:index]
            self.buf = self.buf[index + len(self.CLOSE) :]
            self.inside = False
            call = self._parse(raw)
            if call is not None:
                self.calls.append(call)
                events.append(("tool_call", call))
            else:
                events.append(("text", self.OPEN + raw + self.CLOSE))
        return events

    def finish(self) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        if not self.buf and not self.inside:
            return events
        if self.enabled and self.inside:
            call = self._parse(self.buf)
            if call is not None:
                self.calls.append(call)
                events.append(("tool_call", call))
            else:
                events.append(("text", self.OPEN + self.buf))
        elif self.buf:
            events.append(("text", self.buf))
        self.buf = ""
        self.inside = False
        return events
