"""What the screen reads: the latest value and the latest failure of each
source, and the decisions, kept in memory and guarded by one lock."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

MAX_DECISIONS_KEPT = 200


def now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class SourceState:
    """One source's last good value with its time, and the last failure,
    cleared by the next success."""

    value: Any = None
    value_time: datetime | None = None
    error: str | None = None
    error_time: datetime | None = None

    def succeeded(self, value: Any) -> None:
        self.value = value
        self.value_time = now()
        self.error = None
        self.error_time = None

    def failed(self, error: str) -> None:
        self.error = error
        self.error_time = now()

    def as_json(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "value_time": self.value_time.isoformat() if self.value_time else None,
            "error": self.error,
            "error_time": self.error_time.isoformat() if self.error_time else None,
        }


@dataclass
class HomeState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    camera: SourceState = field(default_factory=SourceState)
    detection: SourceState = field(default_factory=SourceState)
    plug: SourceState = field(default_factory=SourceState)
    energy: SourceState = field(default_factory=SourceState)
    anet: SourceState = field(default_factory=SourceState)
    frame_jpeg: bytes | None = None
    frame_time: datetime | None = None
    frame_size: tuple[int, int] | None = None
    # Counted up on every new frame and every new detection, and announced
    # on `updates`, so the stream, the detector and the screen wake on the
    # change instead of polling.
    frame_sequence: int = 0
    detection_sequence: int = 0
    updates: threading.Condition = field(default_factory=threading.Condition)
    power_history: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=600))
    decisions: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=MAX_DECISIONS_KEPT))

    def announce(self) -> None:
        with self.updates:
            self.updates.notify_all()

    def wait_for_change(self, seen: tuple[int, int], timeout: float) -> tuple[int, int]:
        """Blocks until the frame or detection sequence differs from `seen`,
        or the timeout passes; returns the sequences then."""
        with self.updates:
            self.updates.wait_for(
                lambda: (self.frame_sequence, self.detection_sequence) != seen, timeout=timeout
            )
            return self.frame_sequence, self.detection_sequence

    def add_decision(self, decision: dict[str, Any]) -> None:
        with self.lock:
            self.decisions.appendleft(decision)

    def find_decision(self, decision_id: str) -> dict[str, Any] | None:
        with self.lock:
            return next((item for item in self.decisions if item["id"] == decision_id), None)
