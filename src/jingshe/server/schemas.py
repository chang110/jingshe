"""Request shapes for OpenAI chat/completions and Anthropic messages."""

from __future__ import annotations

import time
from typing import Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


class SamplingMixin(BaseModel):
    model_config = ConfigDict(extra="ignore")

    max_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = Field(default=0, ge=0, le=1_000_000)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=10.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    penalty_last_n: int = Field(default=64, ge=-1, le=1_000_000)
    seed: int | None = Field(default=None, ge=0, le=18_446_744_073_709_551_615)
    logit_bias: dict[str, float] | None = None
    tfs: float = Field(default=0.0, ge=0.0, le=1.0)
    typical: float = Field(default=0.0, ge=0.0, le=1.0)
    top_a: float = Field(default=0.0, ge=0.0, le=1.0)
    xtc_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    xtc_threshold: float = Field(default=0.1, ge=0.0, le=0.5)
    dynatemp_min: float = Field(default=0.0, ge=0.0, le=5.0)
    dynatemp_max: float = Field(default=0.0, ge=0.0, le=5.0)
    dynatemp_exponent: float = Field(default=1.0, ge=0.0, le=10.0)
    smoothing_factor: float = Field(default=0.0, ge=0.0, le=10.0)
    smoothing_curve: float = Field(default=1.0, ge=0.0, le=2.0)
    logprobs: Union[bool, int, None] = False
    top_logprobs: int = Field(default=0, ge=0, le=20)


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")
    include_usage: bool = False


class ChatCompletionRequest(SamplingMixin):
    model: str
    messages: list[Any]
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: Union[str, list[str], None] = None
    n: int = Field(default=1, ge=1, le=128)
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool = True
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None

    def stop_list(self) -> list[str]:
        if self.stop is None:
            return []
        return [self.stop] if isinstance(self.stop, str) else list(self.stop)


class CompletionRequest(SamplingMixin):
    model: str
    prompt: str
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: Union[str, list[str], None] = None
    echo: bool = False
    suffix: str | None = None
    n: int = Field(default=1, ge=1, le=128)
    best_of: int | None = None

    def stop_list(self) -> list[str]:
        if self.stop is None:
            return []
        return [self.stop] if isinstance(self.stop, str) else list(self.stop)


class AnthropicThinking(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["enabled", "disabled"] = "disabled"
    budget_tokens: int | None = Field(default=None, ge=1024)


class AnthropicToolChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["auto", "any", "none", "tool"] = "auto"
    name: str | None = None
    disable_parallel_tool_use: bool = False


class MessagesRequest(SamplingMixin):
    model: str
    messages: list[Any]
    max_tokens: int = Field(default=1024, ge=1, le=1_000_000)
    system: Union[str, list[Any], None] = None
    stream: bool = False
    stop: Union[str, list[str], None] = None
    stop_sequences: list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: AnthropicToolChoice | None = None
    thinking: AnthropicThinking | None = None
    metadata: dict[str, Any] | None = None

    def stop_list(self) -> list[str]:
        values: list[str] = []
        if self.stop is not None:
            values.extend([self.stop] if isinstance(self.stop, str) else self.stop)
        if self.stop_sequences:
            values.extend(self.stop_sequences)
        return values


class CountTokensRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str
    messages: list[Any]
    system: Union[str, list[Any], None] = None
    tools: list[dict[str, Any]] | None = None
    thinking: AnthropicThinking | None = None


class TokenizeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str
    text: str


class DetokenizeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str
    tokens: list[int]


def model_list(names: list[str], created: int | None = None) -> dict:
    stamp = int(time.time()) if created is None else created
    return {
        "object": "list",
        "data": [{"id": n, "object": "model", "created": stamp, "owned_by": "jingshe"} for n in names],
    }
