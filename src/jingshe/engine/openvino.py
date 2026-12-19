"""OpenVINO backend: compiles a model package for an Intel NPU/GPU/CPU device.

The weights-loading path is complete; token-by-token generation for LLM-style
packages is delegated to the native kernel under ``native/`` (see TODO below).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ..config import ModelConfig
from .base import Backend, GenerationParams, LoadedModel, ModelLoadError

_PRECISION = {"fp16": "FP16", "fp32": "FP32", "int8": "INT8", "int4": "INT4"}


def _import_openvino():
    try:
        import openvino as ov
    except ImportError as exc:  # pragma: no cover - depends on the deployment machine
        raise ModelLoadError(f"openvino is not installed: {exc}") from exc
    return ov


class OpenVinoModel(LoadedModel):
    def __init__(self, name: str, device: str, compiled, ov):
        super().__init__(name, "openvino", device)
        self._compiled = compiled
        self._ov = ov

    def generate(self, prompt: str, params: GenerationParams) -> str:
        # TODO(native): route autoregressive generation through the native kernel,
        # which owns the KV cache and the sampler. Non-generating packages can be
        # served here by calling ``self._compiled`` directly.
        raise ModelLoadError(
            f"model '{self.name}': OpenVINO generation is not wired up yet; "
            "use backend=mock for the service skeleton, or implement native/ generation"
        )

    def stream(self, prompt: str, params: GenerationParams) -> Iterator[str]:
        yield self.generate(prompt, params)

    def close(self) -> None:
        self._compiled = None


class OpenVinoBackend(Backend):
    name = "openvino"

    def __init__(self) -> None:
        self._core = None

    def available(self) -> tuple[bool, str]:
        try:
            ov = _import_openvino()
        except ModelLoadError as exc:
            return False, str(exc)
        self._core = ov.Core()
        devices = self._core.available_devices
        return (True, f"openvino devices: {', '.join(devices) or 'none'}") if devices else (False, "no OpenVINO device")

    def devices(self) -> list[str]:
        if self._core is None:
            self.available()
        return list(self._core.available_devices) if self._core else []

    def load(self, config: ModelConfig) -> LoadedModel:
        ov = _import_openvino()
        core = self._core or ov.Core()
        path = Path(config.model)
        if not path.exists():
            raise ModelLoadError(f"model '{config.name}': path not found: {path}")
        try:
            compiled = core.compile_model(str(path), config.device, {"PRECISION": _PRECISION[config.precision]})
        except Exception as exc:  # openvino raises runtime_error, not a fixed type
            raise ModelLoadError(f"model '{config.name}': compile failed on {config.device}: {exc}") from exc
        return OpenVinoModel(config.name, config.device, compiled, ov)