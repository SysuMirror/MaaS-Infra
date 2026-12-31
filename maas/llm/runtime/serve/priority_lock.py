"""Priority-aware re-entrant lock for the plugin generation lane.

Voice / full-duplex output uses priority 0, ordinary requests priority 1, and long think/tool
work priority 2.  The lock keeps the old ``threading.RLock`` calling convention
(``with svc.fifo:`` / ``acquire()`` / ``release()``) while letting a waiting voice request take
the next turn ahead of low-priority FC non-spoken token steps.  Low-priority loops can call
``yield_turn(2, timeout)`` between time slices to wait (without holding the lock) until higher
priority waiters have been served, so a long think/tool call spans several time slices while
voice units keep their latency budget.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass


_PRIORITY_NAMES = {
    "voice": 0, "high": 0, "realtime": 0,
    "normal": 1, "default": 1, "api": 1,
    "low": 2, "background": 2, "think": 2, "tool": 2, "fc_non_spoken": 2,
}


def priority_of(value) -> int:
    """Accept an int priority or a familiar name; unknown names are normal."""
    if isinstance(value, bool):
        return 1
    if isinstance(value, (int, float)):
        return int(value)
    return _PRIORITY_NAMES.get(str(value or "normal").lower(), 1)


@dataclass
class _Waiter:
    thread: int
    priority: int
    seq: int
    arrived: float


class PriorityRLock:
    """A fair-within-priority reentrant lock (smaller priority value wins)."""

    def __init__(self):
        self._cv = threading.Condition()
        self._owner: int | None = None
        self._depth = 0
        self._owner_priority = 1
        self._seq = 0
        self._waiters: list[_Waiter] = []
        self._stats = {
            "acquires": 0,
            "releases": 0,
            "voice_waits": 0,
            "voice_wait_ms": 0.0,
            "voice_wait_max_ms": 0.0,
            "low_waits": 0,
            "low_wait_ms": 0.0,
            "low_yields": 0,
            "low_yield_ms": 0.0,
            "preemptions": 0,
        }

    # ---- helpers (call with self._cv held)
    def _best_index_locked(self) -> int:
        best = 0
        for i in range(1, len(self._waiters)):
            a, b = self._waiters[i], self._waiters[best]
            if (a.priority, a.seq) < (b.priority, b.seq):
                best = i
        return best

    def _is_best_locked(self, w: _Waiter) -> bool:
        if not self._waiters:
            return False
        best = self._waiters[self._best_index_locked()]
        return best is w

    def _remove_locked(self, w: _Waiter) -> None:
        try:
            self._waiters.remove(w)
        except ValueError:
            pass

    def _record_wait_locked(self, priority: int, ms: float) -> None:
        if priority <= 0:
            self._stats["voice_waits"] += 1
            self._stats["voice_wait_ms"] = round(self._stats["voice_wait_ms"] + ms, 3)
            self._stats["voice_wait_max_ms"] = round(max(self._stats["voice_wait_max_ms"], ms), 3)
        elif priority >= 2:
            self._stats["low_waits"] += 1
            self._stats["low_wait_ms"] = round(self._stats["low_wait_ms"] + ms, 3)

    # ---- public API
    def acquire(self, blocking: bool = True, timeout: float | None = None, *,
                priority=1, cancel=None) -> bool:
        pr = priority_of(priority)
        me = threading.get_ident()
        deadline = None if timeout is None or timeout < 0 else time.monotonic() + float(timeout)
        with self._cv:
            if self._owner == me:
                self._depth += 1
                return True
            if cancel is not None and cancel.is_set():
                return False
            if not blocking:
                if self._owner is None and not self._waiters:
                    self._owner = me
                    self._depth = 1
                    self._owner_priority = pr
                    self._stats["acquires"] += 1
                    return True
                return False
            self._seq += 1
            w = _Waiter(me, pr, self._seq, time.monotonic())
            self._waiters.append(w)
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        return False
                    if self._owner is None and self._is_best_locked(w):
                        self._waiters.remove(w)
                        waited_ms = (time.monotonic() - w.arrived) * 1000.0
                        if waited_ms >= 1.0:
                            self._record_wait_locked(pr, waited_ms)
                        self._owner = me
                        self._depth = 1
                        self._owner_priority = pr
                        self._stats["acquires"] += 1
                        if waited_ms >= 1.0 and pr == 0:
                            # a voice request obtained the lane after waiting while somebody held it
                            self._stats["preemptions"] += 1
                        return True
                    now = time.monotonic()
                    wait = 0.1
                    if deadline is not None:
                        rem = deadline - now
                        if rem <= 0:
                            return False
                        wait = min(wait, rem)
                    self._cv.wait(timeout=wait)
            finally:
                if any(x is w for x in self._waiters):
                    self._remove_locked(w)
                    # if the lock is free and a waiter remains, wake the best
                    if self._owner is None and self._waiters:
                        self._cv.notify_all()

    def release(self) -> None:
        with self._cv:
            me = threading.get_ident()
            if self._owner != me:
                raise RuntimeError("release unlocked PriorityRLock")
            self._depth -= 1
            if self._depth > 0:
                return
            self._owner = None
            self._stats["releases"] += 1
            self._cv.notify_all()

    # ---- convenience / scheduling helpers
    @property
    def owner(self):
        with self._cv:
            return self._owner

    def locked(self) -> bool:
        with self._cv:
            return self._owner is not None

    def depth(self) -> int:
        with self._cv:
            return self._depth

    def higher_waiting(self, priority=2) -> bool:
        pr = priority_of(priority)
        with self._cv:
            return any(w.priority < pr for w in self._waiters)

    def yield_turn(self, priority=2, timeout: float = 0.25) -> float:
        """Called by a low-priority loop between time slices (NOT holding the lock).

        Waits until no higher-priority waiter is queued, or ``timeout`` elapsed.  Returns seconds waited.
        """
        pr = priority_of(priority)
        t0 = time.monotonic()
        deadline = t0 + max(0.0, float(timeout))
        with self._cv:
            while any(w.priority < pr for w in self._waiters):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cv.wait(timeout=min(rem, 0.05))
        waited = time.monotonic() - t0
        if waited > 0:
            with self._cv:
                self._stats["low_yields"] += 1
                self._stats["low_yield_ms"] = round(self._stats["low_yield_ms"] + waited * 1000.0, 3)
        return waited

    def stats(self) -> dict:
        with self._cv:
            out = dict(self._stats)
            out["waiters"] = len(self._waiters)
            out["voice_waiting"] = sum(1 for w in self._waiters if w.priority <= 0)
            out["low_waiting"] = sum(1 for w in self._waiters if w.priority >= 2)
            out["owner_priority"] = self._owner_priority if self._owner is not None else None
            out["locked"] = self._owner is not None
            return out

    # ---- RLock-like context manager
    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False

    def at(self, priority=1, *, cancel=None, timeout: float | None = None):
        """Context manager acquiring at a given priority: ``with svc.fifo.at("voice"):``."""
        return _PriorityGuard(self, priority, cancel=cancel, timeout=timeout)


class _PriorityGuard:
    def __init__(self, lock: PriorityRLock, priority, *, cancel=None, timeout=None):
        self.lock = lock
        self.priority = priority
        self.cancel = cancel
        self.timeout = timeout
        self.held = False

    def __enter__(self):
        self.held = self.lock.acquire(priority=self.priority, cancel=self.cancel, timeout=self.timeout)
        return self.held

    def __exit__(self, exc_type, exc, tb):
        if self.held:
            self.lock.release()
        return False
