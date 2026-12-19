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

    model_config = {"populate_by_name": True, "extra": "forbid"}

    @property
    def name(self) -> str:
        return self.alias or Path(self.model).stem


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    api_keys: list[str] = Field(default_factory=list, alias="api-keys")

    model_config = {"populate_by_name": True, "extra": "forbid"}


class ServiceConfig(BaseModel):
    version: Literal[1] = 1
    models: list[ModelConfig] = Field(default_factory=list)
    server: ServerConfig = Field(default_factory=ServerConfig)
    log_level: Literal["debug", "info", "warning", "error"] = Field(default="info", alias="log-level")

    model_config = {"populate_by_name": True, "extra": "forbid"}

    def model_names(self) -> list[str]:
        return [m.name for m in self.models]


def load_config(path: str | Path) -> ServiceConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        return ServiceConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"{path}: invalid configuration\n{exc}") from exc