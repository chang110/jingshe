"""Deterministic in-process backend: lets the service and tests run without an NPU."""

from __future__ import annotations

from typing import Iterator

from ..config import ModelConfig
from .base import Backend, ChatMessage, GenerationParams, LoadedModel


class MockModel(LoadedModel):
    def __init__(self, name: str, device: str, max_context: int):
        super().__init__(name, "mock", device)
        self.max_context = max_context

    def _complete(self, prompt: str, params: GenerationParams) -> str:
        tail = prompt.rsplit(":", 1)[-1].strip()
        return f"[mock:{self.name}] echo: {tail[:200]}"

    def generate(self, prompt: str, params: GenerationParams) -> str:
        return self._complete(prompt, params)[: params.max_tokens]

    def stream(self, prompt: str, params: GenerationParams) -> Iterator[str]:
        text = self.generate(prompt, params)
        for i in range(0, len(text), 8):
            yield text[i : i + 8]

    def chat(self, messages: list[ChatMessage], params: GenerationParams) -> str:
        last = messages[-1].content if messages else ""
        return self._complete(f"user: {last}", params)


class MockBackend(Backend):
    name = "mock"

    def available(self) -> tuple[bool, str]:
        return True, "always available"

    def load(self, config: ModelConfig) -> LoadedModel:
        return MockModel(config.name, config.device, config.max_context)