"""Thread-safe scheduler gates and Prometheus-style metrics for jingshe."""

from __future__ import annotations

import heapq
import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .base import JingsheError, ModelPausedError, QueueFullError, QueueTimeoutError


class RequestCancelled(JingsheError):
    status_code = 499
    error_type = "cancelled"
    code = "request_cancelled"


@dataclass
class Ticket:
    request_id: str
    model: str
    priority: int = 0
    endpoint: str = ""
    enqueued_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    state: str = "new"
    cancel_event: threading.Event = field(default_factory=threading.Event)
    seq: int = 0
    # Live progress, refreshed while tokens are produced so the console can chart throughput.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    first_token_at: float | None = None
    last_token_at: float | None = None
    # Index of the execution slot this ticket occupies, -1 while queued or unassigned.
    slot: int = -1


def _instant_tps(ticket: Ticket) -> float:
    """Decode rate of a running request, measured between its first and last emitted token."""
    first, last = ticket.first_token_at, ticket.last_token_at
    if ticket.completion_tokens > 1 and first is not None and last is not None and last > first:
        return round((ticket.completion_tokens - 1) / (last - first), 2)
    return 0.0


class Lease:
    """Holds one model execution slot; always released by its context manager."""

    def __init__(self, gate: "ModelGate", ticket: Ticket, slot: int):
        self._gate = gate
        self.ticket = ticket
        self.slot = slot
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._gate._release(self.ticket, self.slot)

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()


class ModelGate:
    """Priority FIFO admission control with pause/resume and bounded waiting."""

    def __init__(self, model: str, max_num_seqs: int = 1, max_queue: int = 0, queue_timeout_ms: int = 30_000):
        if max_num_seqs < 1:
            raise ValueError("max_num_seqs must be >= 1")
        if max_queue < 0 or queue_timeout_ms < 0:
            raise ValueError("queue limits must be non-negative")
        self.model = model
        self.max_num_seqs = max_num_seqs
        self.max_queue = max_queue
        self.queue_timeout_ms = queue_timeout_ms
        self._cv = threading.Condition()
        self._waiting: list[tuple[int, int, Ticket]] = []
        self._seq = itertools.count(1)
        self._active: dict[int, Ticket] = {}
        self._paused = False
        self.paused_at: float | None = None
        self.admitted = 0
        self.timed_out = 0
        self.rejected_full = 0

    @property
    def paused(self) -> bool:
        return self._paused

    def _live_waiting(self) -> list[Ticket]:
        self._waiting = [item for item in self._waiting if item[2].state == "waiting" and not item[2].cancel_event.is_set()]
        heapq.heapify(self._waiting)
        return [item[2] for item in sorted(self._waiting, key=lambda item: (item[0], item[1]))]

    def _assign(self, ticket: Ticket) -> Lease | None:
        if len(self._active) >= self.max_num_seqs:
            return None
        slot = next(i for i in range(self.max_num_seqs) if i not in self._active)
        ticket.state = "running"
        ticket.slot = slot
        ticket.started_at = time.monotonic()
        self._active[slot] = ticket
        return Lease(self, ticket, slot)

    def acquire(self, ticket: Ticket, timeout_ms: int | None = None) -> Lease:
        timeout = self.queue_timeout_ms if timeout_ms is None else timeout_ms
        # Basalt semantics: 0 means no bound for both queue depth and wait time.
        deadline = time.monotonic() + timeout / 1000.0 if timeout > 0 else None
        with self._cv:
            if self._paused:
                ticket.state = "rejected_paused"
                raise ModelPausedError(f"model '{self.model}' is paused")
            if ticket.cancel_event.is_set():
                ticket.state = "cancelled"
                raise RequestCancelled("request was cancelled before admission")
            # Fast path: idle slot and nobody ahead in the priority queue.
            live = self._live_waiting()
            if not live and len(self._active) < self.max_num_seqs:
                lease = self._assign(ticket)
                assert lease is not None
                self.admitted += 1
                return lease
            if self.max_queue > 0 and len(live) >= self.max_queue:
                self.rejected_full += 1
                ticket.state = "rejected_full"
                raise QueueFullError(
                    f"model '{self.model}' queue is full ({self.max_queue} waiting, {len(self._active)} active)"
                )
            ticket.seq = next(self._seq)
            ticket.state = "waiting"
            heapq.heappush(self._waiting, (-int(ticket.priority), ticket.seq, ticket))
            while True:
                self._live_waiting()
                if ticket.cancel_event.is_set():
                    ticket.state = "cancelled"
                    self._cv.notify_all()
                    raise RequestCancelled("request was cancelled in queue")
                if self._waiting and self._waiting[0][2] is ticket and not self._paused:
                    lease = self._assign(ticket)
                    if lease is not None:
                        heapq.heappop(self._waiting)
                        self.admitted += 1
                        self._cv.notify_all()
                        return lease
                if deadline is None:
                    self._cv.wait(timeout=0.1)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        ticket.state = "timed_out"
                        self.timed_out += 1
                        self._cv.notify_all()
                        raise QueueTimeoutError(
                            f"model '{self.model}' did not become available within {timeout} ms"
                        )
                    self._cv.wait(timeout=remaining)

    def _release(self, ticket: Ticket, slot: int) -> None:
        with self._cv:
            owner = self._active.get(slot)
            if owner is ticket:
                del self._active[slot]
                ticket.state = "finished"
                self._cv.notify_all()

    def pause(self) -> dict:
        with self._cv:
            self._paused = True
            self.paused_at = time.time()
            self._cv.notify_all()
            return self.snapshot()

    def resume(self) -> dict:
        with self._cv:
            self._paused = False
            self.paused_at = None
            self._cv.notify_all()
            return self.snapshot()

    def cancel_waiting(self, request_id: str) -> bool:
        with self._cv:
            found = False
            for _, _, ticket in self._waiting:
                if ticket.request_id == request_id and ticket.state == "waiting":
                    ticket.cancel_event.set()
                    found = True
            self._cv.notify_all()
            return found

    def snapshot(self) -> dict:
        with self._cv:
            live = self._live_waiting()
            slots = []
            for i in range(self.max_num_seqs):
                ticket = self._active.get(i)
                if ticket is not None:
                    slots.append({
                        "id": i,
                        "state": "generating",
                        "task_id": ticket.request_id,
                        "model": self.model,
                        "prompt_tokens": ticket.prompt_tokens,
                        "completion_tokens": ticket.completion_tokens,
                        "elapsed_seconds": round(max(0.0, time.monotonic() - (ticket.started_at or time.monotonic())), 3),
                        "tokens_per_second": _instant_tps(ticket),
                    })
                else:
                    slots.append({"id": i, "state": "paused" if self._paused else "idle", "task_id": None, "model": self.model})
            return {
                "model": self.model,
                "paused": self._paused,
                "active": len(self._active),
                "queued": len(live),
                "max_num_seqs": self.max_num_seqs,
                "max_queue": self.max_queue,
                "queue_timeout_ms": self.queue_timeout_ms,
                "slots": slots,
                "queue": [
                    {"id": t.request_id, "priority": t.priority, "endpoint": t.endpoint, "model": self.model}
                    for t in live
                ],
                "admitted": self.admitted,
                "timed_out": self.timed_out,
                "rejected_full": self.rejected_full,
            }

    def gauges(self) -> tuple[int, int]:
        with self._cv:
            return len(self._active), len(self._live_waiting())


class Metrics:
    """Small Prometheus text exposition + JSON snapshot exporter."""

    HIST_BUCKETS: dict[str, tuple[float, ...]] = {
        "jingshe_request_queue_time_seconds": (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0),
        "jingshe_request_duration_seconds": (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0),
        "jingshe_time_to_first_token_seconds": (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
        "jingshe_time_per_output_token_seconds": (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0),
        "jingshe_prefill_seconds": (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
        "jingshe_decode_seconds": (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
        "jingshe_prefill_tokens_per_second": (10, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000),
        "jingshe_decode_tokens_per_second": (1, 2, 5, 10, 20, 50, 100, 250, 500, 1000),
    }

    RECENT_CAPACITY = 256

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._hists: dict[tuple[str, tuple[tuple[str, str], ...]], dict[str, Any]] = {}
        self._recent: deque[dict] = deque(maxlen=self.RECENT_CAPACITY)
        self.started = time.time()

    def record_recent(self, sample: dict) -> None:
        """Keep the newest per-request throughput sample for the live console charts."""
        with self._lock:
            self._recent.append(sample)

    def recent(self, limit: int = 128) -> list[dict]:
        with self._lock:
            return list(self._recent)[-limit:]

    def inc(self, name: str, value: float = 1.0, **labels: Any) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value

    def observe(self, name: str, value: float, **labels: Any) -> None:
        if value != value:  # NaN guard
            return
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        buckets = self.HIST_BUCKETS.get(name, ())
        with self._lock:
            hist = self._hists.get(key)
            if hist is None:
                hist = {"count": 0, "sum": 0.0, "buckets": [0] * len(buckets)}
                self._hists[key] = hist
            hist["count"] += 1
            hist["sum"] += float(value)
            for i, bound in enumerate(buckets):
                if value <= bound:
                    hist["buckets"][i] += 1

    def counter_total(self, name: str, **labels: Any) -> float:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            return self._counters.get(key, 0.0)

    @staticmethod
    def _render_labels(labels: tuple[tuple[str, str], ...], extra: tuple[tuple[str, str], ...] = ()) -> str:
        items = labels + extra
        if not items:
            return ""
        def esc(text: str) -> str:
            return text.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
        return "{" + ",".join(f'{k}="{esc(v)}"' for k, v in items) + "}"

    @staticmethod
    def _num(value: float) -> str:
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        return format(value, ".9g")

    def render_prometheus(self, gauges: dict[str, list[tuple[tuple[tuple[str, str], ...], float]]] | None = None) -> str:
        lines: list[str] = []
        with self._lock:
            counters = dict(self._counters)
            hists = {k: {"count": v["count"], "sum": v["sum"], "buckets": list(v["buckets"])} for k, v in self._hists.items()}
        for (name, labels), value in sorted(counters.items()):
            lines.append(f"{name}{self._render_labels(labels)} {self._num(value)}")
        hist_names = sorted({name for name, _ in hists})
        for name in hist_names:
            bounds = self.HIST_BUCKETS.get(name, ())
            lines.append(f"# TYPE {name} histogram")
            for (hname, labels), hist in sorted(hists.items()):
                if hname != name:
                    continue
                for bound, cumulative in zip(bounds, hist["buckets"]):
                    lines.append(f"{name}_bucket{self._render_labels(labels, (('le', self._num(bound)),))} {cumulative}")
                lines.append(f"{name}_bucket{self._render_labels(labels, (('le', '+Inf'),))} {hist['count']}")
                lines.append(f"{name}_sum{self._render_labels(labels)} {self._num(hist['sum'])}")
                lines.append(f"{name}_count{self._render_labels(labels)} {hist['count']}")
        for name, samples in sorted((gauges or {}).items()):
            lines.append(f"# TYPE {name} gauge")
            for labels, value in samples:
                lines.append(f"{name}{self._render_labels(labels)} {self._num(value)}")
        return "\n".join(lines) + "\n"

    def snapshot(self) -> dict:
        with self._lock:
            counters = [
                {"name": name, "labels": dict(labels), "value": value}
                for (name, labels), value in sorted(self._counters.items())
            ]
            histograms = []
            for (name, labels), hist in sorted(self._hists.items()):
                count = hist["count"]
                histograms.append({
                    "name": name,
                    "labels": dict(labels),
                    "count": count,
                    "sum": hist["sum"],
                    "mean": hist["sum"] / count if count else 0.0,
                    "buckets": dict(zip((str(b) for b in self.HIST_BUCKETS.get(name, ())), hist["buckets"])),
                })
        return {"counters": counters, "histograms": histograms, "uptime_seconds": time.time() - self.started}
