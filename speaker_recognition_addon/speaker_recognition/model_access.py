"""Cooperative access to the primary encoder and its committed profile state."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from threading import Condition, Event
from types import TracebackType
from typing import Iterator, Optional


class ModelAccess:
    """Run one operation at a time, prioritizing Assist between enrollment samples.

    One live waiter gets a bounded grace period. A waiting enrollment or sync
    step gets a turn after at most two live calls. Within that background queue
    tickets are FIFO. Health and diagnostics never wait or displace a waiter.
    """

    def __init__(self) -> None:
        self._changed = Condition()
        self._active = False
        self._live_waiting = False
        self._background: deque[object] = deque()
        self._live_burst = 0
        self._requests = 0
        self._busy = 0

    def live_counts(self) -> tuple[int, int]:
        """Return process-local admission attempts and refusals, without user data."""
        with self._changed:
            return self._requests, self._busy

    def _live_turn(self) -> bool:
        return self._live_waiting and (not self._background or self._live_burst < 2)

    def acquire_live(self, timeout: float) -> bool:
        """Only one request can wait for the current model operation."""
        with self._changed:
            self._requests += 1
            if self._live_waiting:
                self._busy += 1
                return False
            self._live_waiting = True
            try:
                if not self._changed.wait_for(
                    lambda: not self._active and self._live_turn(), timeout=timeout
                ):
                    self._busy += 1
                    return False
                self._active = True
                self._live_burst += 1
                return True
            finally:
                self._live_waiting = False
                self._changed.notify_all()

    def acquire(self, blocking: bool = True) -> bool:
        """Take one background step, or probe availability without queuing."""
        with self._changed:
            if not blocking:
                if self._active or self._live_waiting or self._background:
                    return False
            else:
                if not self._background:
                    self._live_burst = 0
                ticket = object()
                self._background.append(ticket)
                try:
                    self._changed.wait_for(
                        lambda: not self._active and not self._live_turn()
                        and self._background[0] is ticket
                    )
                finally:
                    self._background.remove(ticket)
                    self._changed.notify_all()
            self._active = True
            self._live_burst = 0
            return True

    def release(self) -> None:
        with self._changed:
            if not self._active:
                raise RuntimeError("Model access was not acquired")
            self._active = False
            self._changed.notify_all()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self.release()


class PreviewBusy(RuntimeError):
    """An advisory job was superseded or another speaker owns the preview slot."""


class PreviewQueue:
    """Keep only the latest pending preview for the speaker being analyzed."""

    def __init__(self) -> None:
        self._changed = Condition()
        self._speaker: Optional[str] = None
        self._active = False
        self._latest: Optional[Event] = None

    @contextmanager
    def claim(self, speaker: str) -> Iterator[Event]:
        cancel = Event()
        with self._changed:
            if self._latest is not None:
                if self._speaker != speaker:
                    raise PreviewBusy
                self._latest.set()
            self._speaker, self._latest = speaker, cancel
            self._changed.notify_all()
            self._changed.wait_for(lambda: not self._active or cancel.is_set())
            if cancel.is_set():
                raise PreviewBusy
            self._active = True
        try:
            yield cancel
        finally:
            with self._changed:
                if self._latest is cancel:
                    self._speaker = self._latest = None
                self._active = False
                self._changed.notify_all()
