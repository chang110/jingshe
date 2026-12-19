"""OpenAI-compatible request shapes (the subset a chat service needs)."""

from __future__ import annotations

import time
from typing import Union

from pydantic import BaseModel, Field


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[dict]
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float = 0.7
    top_p: float = 1.0
    stop: Union[str, list[str], None] = None
    stream: bool = False

    model_config = {"extra": "ignore"}

    def stop_list(self) -> tuple[str, ...]:
        if self.stop is None:
            return ()
        return (self.stop,) if isinstance(self.stop, str) else tuple(self.stop)


def model_list(names: list[str]) -> dict:
    return {
        "object": "list",
        "data": [
            {"id": n, "object": "model", "created": int(time.time()), "owned_by": "jingshe"} for n in names
        ],
    }