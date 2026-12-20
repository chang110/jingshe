"""Deterministic in-process backend: lets the service and tests run without an NPU."""

from __future__ import annotations

import math
from typing import Iterator

from ..config import ModelConfig
from .base import Backend, ChatMessage, GenerationParams, GenerationResult, GenerationStream, LoadedModel, TokenEvent


class MockModel(LoadedModel):
    tokenizer_capable = True
    thinking_capable = False

    def __init__(self, name: str, device: str, max_context: int):
        super().__init__(name, "mock", device)
        self.max_context = max_context
        self.eos_token_ids = (0,)
        self.chat_template = ""

    def _complete(self, prompt: str, params: GenerationParams) -> str:
        tail = prompt.rsplit(":", 1)[-1].strip()
        return f"[mock:{self.name}] echo: {tail[:200]}"

    def generate(self, prompt: str, params: GenerationParams) -> str:
        return self._complete(prompt, params)[: params.max_tokens]

    def stream(self, prompt: str, params: GenerationParams) -> Iterator[str]:
        text = self.generate(prompt, params)
        for i in range(0, len(text), 8):
            yield text[i : i + 8]

    def stream_detailed(self, prompt: str, params: GenerationParams) -> GenerationStream:
        model = self

        class _MockStream(GenerationStream):
            def __init__(self):
                super().__init__()
                self._cancelled = False

            def cancel(self) -> None:
                self._cancelled = True

            def __iter__(self):
                full = model._complete(prompt, params)
                text = full[: params.max_tokens]
                self.result = GenerationResult(prompt_tokens=len(prompt), completion_tokens=0)
                self.result.finish_reason = "length" if len(full) > len(text) else "stop"
                token_id = 1
                for i in range(0, len(text), 5):
                    if self._cancelled:
                        self.result.cancelled = True
                        self.result.finish_reason = "cancelled"
                        return
                    piece = text[i : i + 5]
                    event = TokenEvent(text=piece, id=token_id)
                    token_id += 1
                    if params.logprobs:
                        event.logprob = -0.25
                        if params.top_logprobs > 0:
                            event.top_logprobs = tuple((event.id + k, -0.25 - 0.5 * k) for k in range(params.top_logprobs))
                    self.result.completion_tokens += 1
                    yield event
                self.result.prefill_ms = 0.0
                self.result.decode_ms = 0.0
                self.result.ttft_ms = 0.0

        return _MockStream()

    def tokenize(self, text: str) -> list[int]:
        return [ord(ch) for ch in text]

    def detokenize(self, ids: list[int]) -> str:
        return "".join(chr(i) if 0 <= i <= 0x10FFFF else "?" for i in ids)

    def chat(self, messages: list[ChatMessage], params: GenerationParams) -> str:
        last = messages[-1].content if messages else ""
        return self._complete(f"user: {last}", params)[: params.max_tokens]


class MockBackend(Backend):
    name = "mock"

    def available(self) -> tuple[bool, str]:
        return True, "always available"

    def load(self, config: ModelConfig) -> LoadedModel:
        return MockModel(config.name, config.device, config.max_context)
