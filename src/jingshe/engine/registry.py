"""Model registry: resolves aliases, loads models lazily, and tracks health."""

from __future__ import annotations

import logging
import threading

from ..config import ModelConfig, ServiceConfig
from .base import Backend, LoadedModel, ModelLoadError, ModelNotFoundError
from .mock import MockBackend
from .native import NativeBackend
from .openvino import OpenVinoBackend

log = logging.getLogger(__name__)

_BACKENDS: dict[str, type[Backend]] = {
    "native": NativeBackend,
    "openvino": OpenVinoBackend,
    "mock": MockBackend,
}


class Engine:
    def __init__(self, config: ServiceConfig):
        self.config = config
        self._by_alias: dict[str, ModelConfig] = {m.name: m for m in config.models}
        if len(self._by_alias) != len(config.models):
            raise ValueError("duplicate model alias in configuration")
        self._backends: dict[str, Backend] = {}
        self._loaded: dict[str, LoadedModel] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()

    def backend(self, name: str) -> Backend:
        if name not in self._backends:
            try:
                self._backends[name] = _BACKENDS[name]()
            except KeyError:
                raise ValueError(f"unknown backend: {name}") from None
        return self._backends[name]

    def names(self) -> list[str]:
        return list(self._by_alias)

    def get(self, alias: str) -> LoadedModel:
        if alias in self._loaded:
            return self._loaded[alias]
        if alias in self._errors:
            raise ModelLoadError(f"model '{alias}': {self._errors[alias]}")
        spec = self._by_alias.get(alias)
        if spec is None:
            raise ModelNotFoundError(f"unknown model '{alias}'; configured: {', '.join(self.names()) or 'none'}")
        with self._lock:
            if alias in self._loaded:
                return self._loaded[alias]
            log.info("loading model %s on %s", alias, spec.device)
            try:
                model = self.backend(spec.backend).load(spec)
            except ModelLoadError as exc:
                self._errors[alias] = str(exc)
                raise
            self._loaded[alias] = model
            self._errors.pop(alias, None)
            return model

    def health(self) -> dict:
        """Per-model readiness, reported by /health without loading anything."""
        models = {}
        for alias, spec in self._by_alias.items():
            if alias in self._loaded:
                models[alias] = "loaded"
            elif alias in self._errors:
                models[alias] = f"error: {self._errors[alias]}"
            else:
                ok, reason = self.backend(spec.backend).available()
                models[alias] = "ready" if ok else f"unavailable: {reason}"
        return {"loaded": bool(self._loaded) or not self._by_alias, "models": models}

    def close(self) -> None:
        for model in self._loaded.values():
            model.close()
        self._loaded.clear()