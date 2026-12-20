"""Backend-neutral contracts: every NPU runtime implements these."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Literal

Role = Literal["system", "user", "assistant", "tool", "developer"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class GenerationParams:
    """Unified request parameters. Mirrors basalt's request sampling fields."""

    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 1.0
    stop: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict)
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    penalty_last_n: int = 64
    seed: int = -1
    logit_bias: dict[int, float] = field(default_factory=dict)
    tfs: float = 0.0
    typical: float = 0.0
    top_a: float = 0.0
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    dynatemp_min: float = 0.0
    dynatemp_max: float = 0.0
    dynatemp_exponent: float = 1.0
    smoothing_factor: float = 0.0
    smoothing_curve: float = 1.0
    logprobs: bool = False
    top_logprobs: int = 0
    max_prompt_tokens: int = 0


@dataclass
class TokenEvent:
    """One generated token; text is the stable incremental suffix."""

    text: str
    id: int = -1
    logprob: float | None = None
    top_logprobs: tuple[tuple[int, float], ...] = ()


@dataclass
class GenerationResult:
    ok: bool = True
    cancelled: bool = False
    finish_reason: str = "stop"  # stop | length | cancelled | error
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    ttft_ms: float = 0.0
    cached_tokens: int = 0
    # Native-only host wall-clock breakdown; empty for backends that do not report it.
    profile: dict[str, float] = field(default_factory=dict)


class GenerationStream:
    """Iterator over TokenEvents that exposes the final result after exhaust.

    ``for event in stream`` yields events; once the loop ends, ``stream.result``
    carries token counts, timings and the truthful finish reason.
    """

    def __init__(self) -> None:
        self.result = GenerationResult()

    def __iter__(self) -> Iterator[TokenEvent]:  # pragma: no cover - abstract
        raise NotImplementedError


class JingsheError(Exception):
    """Base class for errors surfaced to clients as HTTP 5xx/4xx."""

    status_code = 500
    error_type = "server_error"
    code: str | None = None


class ModelNotFoundError(JingsheError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "model_not_found"


class ModelLoadError(JingsheError):
    status_code = 503
    error_type = "server_error"


class ModelInferenceError(JingsheError):
    status_code = 500


class ContextLengthError(JingsheError):
    status_code = 400
    error_type = "invalid_request_error"
    code = "context_length_exceeded"


class ModelBusyError(JingsheError):
    status_code = 409
    error_type = "model_busy"
    code = "model_busy"


class QueueFullError(JingsheError):
    status_code = 429
    error_type = "rate_limit_error"
    code = "queue_full"


class QueueTimeoutError(JingsheError):
    status_code = 503
    error_type = "server_error"
    code = "queue_timeout"


class ModelPausedError(JingsheError):
    status_code = 503
    error_type = "server_error"
    code = "model_paused"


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

    backend: str = "base"
    tokenizer_capable = False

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

    def stream_detailed(self, prompt: str, params: GenerationParams) -> GenerationStream:
        """Token-level stream with logprobs/timings; adapts backends that only stream text."""
        outer = self

        class _Adapted(GenerationStream):
            def __iter__(self) -> Iterator[TokenEvent]:
                text = ""
                self.result = GenerationResult(finish_reason="stop")
                for i, piece in enumerate(outer.stream(prompt, params)):
                    text += piece
                    yield TokenEvent(text=piece, id=i)
                self.result.completion_tokens = len(text)
                self.result.prompt_tokens = len(prompt)
                self.result.finish_reason = "stop"

        return _Adapted()

    def tokenize(self, text: str) -> list[int]:
        raise NotImplementedError("backend has no tokenizer")

    def detokenize(self, ids: list[int]) -> str:
        raise NotImplementedError("backend has no tokenizer")

    def chat(self, messages: list[ChatMessage], params: GenerationParams) -> str:
        """Default single-turn prompt rendering; backends with a chat template override this."""
        prompt = "\n".join(f"{m.role}: {m.content}" for m in messages)
        return self.generate(prompt, params)

    def close(self) -> None:
        """Release device memory. The default is a no-op."""
