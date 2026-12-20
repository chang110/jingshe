"""Service configuration, loaded from JSON and validated with pydantic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError


class ModelConfig(BaseModel):
    """One loadable model: weights location plus the runtime knobs for it."""

    model: str = Field(description="Path to the model package (OpenVINO IR dir, .onnx, or export).")
    alias: str | None = Field(default=None, description="Name exposed through the OpenAI API; defaults to the file stem.")
    backend: Literal["native", "openvino", "mock"] = "native"
    device: str = Field(default="NPU", description="OpenVINO device: NPU, GPU, CPU, AUTO, or MULTI:{...}.")
    precision: Literal["fp16", "fp32", "int8", "int4"] = "fp16"
    max_context: int = Field(default=4096, alias="max-context", ge=1, le=1_000_000)
    device_id: int = Field(default=0, alias="device-id")
    max_num_seqs: int = Field(default=1, alias="max-num-seqs", ge=1, le=64)
    max_queue: int = Field(default=0, alias="max-queue", ge=0, le=4096)
    queue_timeout_ms: int = Field(default=30_000, alias="queue-timeout-ms", ge=0, le=86_400_000)
    npu_max_prompt_len: int | None = Field(
        default=None,
        alias="npu-max-prompt-len",
        ge=64,
        le=1_000_000,
        description="NPUW static prompt window; defaults to 512 on NPU 3720 and 1024 elsewhere.",
    )
    npu_min_response_len: int | None = Field(
        default=None,
        alias="npu-min-response-len",
        ge=64,
        le=1_000_000,
        description="NPUW static response window; defaults to 64 on NPU 3720 and 128 elsewhere.",
    )
    npu_compiler_dq: bool | None = Field(
        default=None,
        alias="npu-compiler-dq",
        description="Force compiler dynamic quantization; auto disables it on NPU 3720 for INT8 IRs.",
    )
    npu_fold: bool | None = Field(
        default=None,
        alias="npu-fold",
        description=(
            "NPUW layer folding; auto unfolds on NPU 3720 (~50ms/decode step, ~3min first compile "
            "with cache) instead of ~1s/step folded."
        ),
    )
    npu_tiles: int | None = Field(
        default=None,
        alias="npu-tiles",
        ge=1,
        le=32,
        description=(
            "Force the driver's NPU_TILES compilation property. NPU 3720 has two tiles but NPUW "
            "keeps single-tile settings for it; benchmarking hook with its own compile cache. "
            "None keeps the NPUW default."
        ),
    )
    npu_prefill_hint: str | None = Field(
        default=None,
        alias="npu-prefill-hint",
        description=(
            "NPUW_LLM_PREFILL_HINT override (STATIC or DYNAMIC). STATIC forces the static prefill "
            "graph; DYNAMIC keeps the driver's chunked prefill. None keeps the default."
        ),
    )
    speculative: bool | None = Field(
        default=None,
        description=(
            "NPU speculative decoding: n-gram suffix-lookup candidates verified K-at-a-time "
            "(NPUW_LLM_MAX_GENERATION_TOKEN_LEN). Applies to greedy generation on NPU only; "
            "sampled requests keep the classic single-token loop. None keeps it off."
        ),
    )
    spec_max_tokens: int | None = Field(
        default=None,
        alias="spec-max-tokens",
        ge=2,
        le=64,
        description="Candidates per speculative verify round; NPUW aligns the value up to 8. Default 8.",
    )

    model_config = {"populate_by_name": True, "extra": "forbid"}

    @property
    def name(self) -> str:
        return self.alias or Path(self.model).stem


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    api_keys: list[str] = Field(default_factory=list, alias="api-keys")
    cors_origins: list[str] = Field(default_factory=list, alias="cors-origins")

    model_config = {"populate_by_name": True, "extra": "forbid"}


class ServiceConfig(BaseModel):
    version: Literal[1] = 1
    models: list[ModelConfig] = Field(default_factory=list)
    server: ServerConfig = Field(default_factory=ServerConfig)
    log_level: Literal["debug", "info", "warning", "error"] = Field(default="info", alias="log-level")
    default_priority: int = Field(default=0, alias="default-priority", ge=-100, le=100)

    model_config = {"populate_by_name": True, "extra": "forbid"}

    def model_names(self) -> list[str]:
        return [m.name for m in self.models]


def load_config(path: str | Path) -> ServiceConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        return ServiceConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"{path}: invalid configuration\n{exc}") from exc
