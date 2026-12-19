"""Backend-neutral contracts: every NPU runtime implements these."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class GenerationParams:
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 1.0
    stop: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict)


class JingsheError(Exception):
    """Base class for errors surfaced to clients as HTTP 5xx/4xx."""


class ModelNotFoundError(JingsheError):
    """The requested model alias is not in the configuration."""


class ModelLoadError(JingsheError):
    """Weights or the runtime could not be prepared for a configured model."""


class Backend:
    """A runtime (OpenVINO, mock, ...) that can compile and run model packages."""

    name: str = "base"

    @abstractmethod
    def available(self) -> tuple[bool, str]:
        """Return (usable, reason). Reason explains a missing driver, library, or device."""

    @abstractmethod
    def load(self, config) -> "LoadedModel":
        """Compile weights for the configured device and return a runnable model."""


class LoadedModel(ABC):
    """A single loaded model, owned by the engine and shared across requests."""

    def __init__(self, name: str, backend: str, device: str):
        self.name = name
        self.backend = backend
        self.device = device

    @abstractmethod
    def generate(self, prompt: str, params: GenerationParams) -> str:
        ...

    @abstractmethod
    def stream(self, prompt: str, params: GenerationParams) -> Iterator[str]:
        ...

    def chat(self, messages: list[ChatMessage], params: GenerationParams) -> str:
        """Default single-turn prompt rendering; backends with a chat template override this."""
        prompt = "\n".join(f"{m.role}: {m.content}" for m in messages)
        return self.generate(prompt, params)

    def close(self) -> None:
        """Release device memory. The default is a no-op."""