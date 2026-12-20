"""Model registry: resolves aliases, loads models lazily, and tracks health."""

from __future__ import annotations

import logging
import threading

from ..config import ModelConfig, ServiceConfig
from .base import Backend, LoadedModel, ModelBusyError, ModelLoadError, ModelNotFoundError, ModelPausedError
from .mock import MockBackend
from .native import NativeBackend
from .openvino import OpenVinoBackend
from .runtime import Metrics, ModelGate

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
        self._sleeping: set[str] = set()
        self._lock = threading.Lock()
        self.metrics = Metrics()
        self._gates: dict[str, ModelGate] = {}
        for spec in config.models:
            self._gates[spec.name] = ModelGate(
                spec.name,
                max_num_seqs=spec.max_num_seqs,
                max_queue=spec.max_queue,
                queue_timeout_ms=spec.queue_timeout_ms,
            )

    def backend(self, name: str) -> Backend:
        if name not in self._backends:
            try:
                self._backends[name] = _BACKENDS[name]()
            except KeyError:
                raise ValueError(f"unknown backend: {name}") from None
        return self._backends[name]

    def names(self) -> list[str]:
        return list(self._by_alias)

    def gate(self, alias: str) -> ModelGate:
        if alias not in self._gates:
            raise ModelNotFoundError(f"unknown model '{alias}'; configured: {', '.join(self.names()) or 'none'}")
        return self._gates[alias]

    def slots(self) -> dict:
        return {
            "object": "list",
            "data": [self._gates[name].snapshot() for name in self._by_alias],
        }

    def pause(self, alias: str | None = None) -> list[str]:
        names = [self.gate(alias).model] if alias is not None else list(self._gates)
        for name in names:
            self._gates[name].pause()
        return names

    def resume(self, alias: str | None = None) -> list[str]:
        names = [self.gate(alias).model] if alias is not None else list(self._gates)
        for name in names:
            self._gates[name].resume()
        return names

    def load(self, alias: str) -> LoadedModel:
        self.gate(alias)
        if alias in self._sleeping:
            raise ModelPausedError(f"model '{alias}' is asleep; wake it before loading")
        return self.get(alias)

    def unload(self, alias: str | None = None) -> list[str]:
        if alias is not None:
            self.gate(alias)
            names = [alias] if alias in self._loaded else []
        else:
            names = list(self._loaded)
        busy = [name for name in names if any(self._gates[name].gauges())]
        if busy:
            raise ModelBusyError(f"model busy: {', '.join(busy)}")
        unloaded: list[str] = []
        with self._lock:
            for name in names:
                model = self._loaded.pop(name, None)
                if model is not None:
                    model.close()
                    unloaded.append(name)
                self._errors.pop(name, None)
        return unloaded

    def sleep(self, alias: str | None = None) -> list[str]:
        with self._lock:
            if alias is not None:
                self.gate(alias)
                if alias in self._sleeping:
                    return [alias]
                if alias not in self._loaded:
                    raise ModelLoadError(f"model '{alias}' is not loaded")
                names = [alias]
            else:
                names = list(self._loaded)
            busy = [name for name in names if any(self._gates[name].gauges())]
            if busy:
                raise ModelBusyError(f"model busy: {', '.join(busy)}")
            for name in names:
                model = self._loaded.pop(name)
                model.close()
                self._sleeping.add(name)
            return names

    def wake(self, alias: str | None = None) -> list[str]:
        with self._lock:
            if alias is not None:
                self.gate(alias)
                names = [alias] if alias in self._sleeping else []
            else:
                names = [name for name in self._by_alias if name in self._sleeping]
            for name in names:
                self._sleeping.discard(name)
            return names

    def gauges(self) -> dict:
        running = 0
        waiting = 0
        total_slots = 0
        states: list[tuple[tuple[tuple[str, str], ...], float]] = []
        contexts: list[tuple[tuple[tuple[str, str], ...], float]] = []
        for name, gate in self._gates.items():
            a, q = gate.gauges()
            running += a
            waiting += q
            total_slots += gate.max_num_seqs
            if name in self._loaded:
                state = "generating" if a else "idle"
                ctx = getattr(self._loaded[name], "max_context", self._by_alias[name].max_context)
            elif name in self._errors:
                state = "failed"
                ctx = self._by_alias[name].max_context
            else:
                state = "unloaded"
                ctx = self._by_alias[name].max_context
            for candidate in ("idle", "generating", "failed", "unloaded", "asleep"):
                states.append(((("model_name", name), ("state", candidate)), 1.0 if candidate == state else 0.0))
            contexts.append(((("model_name", name),), float(ctx)))
        return {
            "jingshe_requests_running": [((), float(running))],
            "jingshe_requests_waiting": [((), float(waiting))],
            "jingshe_request_slots": [((), float(total_slots))],
            "jingshe_model_state": states,
            "jingshe_max_context_tokens": contexts,
        }

    def get(self, alias: str) -> LoadedModel:
        if alias in self._sleeping:
            raise ModelPausedError(f"model '{alias}' is asleep; wake it first")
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
            if alias in self._sleeping:
                raise ModelPausedError(f"model '{alias}' is asleep; wake it first")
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
            elif alias in self._sleeping:
                models[alias] = "asleep"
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
        self._sleeping.clear()
