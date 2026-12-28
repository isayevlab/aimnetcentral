"""Process-wide reader-writer lock separating CUDA-graph capture from other AIMNet GPU work.

During a CUDA-graph capture, PyTorch puts the process in global capture mode and Warp redirects its
device-wide current stream to the capture stream. Any CUDA or Warp call from another thread in the
same process during that window can fail with ``operation not permitted when stream is capturing``,
record foreign Warp kernels into the graph, corrupt results, or trigger an illegal memory access (#185).

* Non-capturing AIMNet CUDA operations (regular evaluation, feature extraction, HVPs, graph replays,
  pool clears, wrapper transfers) acquire the **shared** lock via :func:`cuda_work`. Independent
  non-capturing calls run concurrently without serializing against each other. CPU calls are a no-op.
* CUDA-graph capture acquires the **exclusive** lock via :func:`cuda_capture`, waiting for active
  AIMNet CUDA calls to finish and holding back new ones until capture ends. Writers take priority
  over newly arriving readers so captures do not starve under continuous multi-threaded load.
* Both sides are reentrant on the same thread (shared -> shared, exclusive -> exclusive, and
  exclusive -> shared). Upgrading shared -> exclusive on the same thread is forbidden and raises
  ``RuntimeError`` immediately rather than deadlocking.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any

import torch


class _CaptureLock:
    """Writer-preferring, thread-reentrant reader-writer lock."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers: int = 0
        self._thread_reads: dict[int, int] = {}
        self._writer: int | None = None
        self._writer_depth: int = 0
        self._writers_waiting: int = 0

    def acquire_shared(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer == tid:
                return
            depth = self._thread_reads.get(tid, 0)
            if depth > 0:
                # Reentering shared on the same thread must bypass waiting writers, otherwise a
                # recursive call (such as batched Hessian) would deadlock against a pending capture.
                self._thread_reads[tid] = depth + 1
                return
            while self._writer is not None or self._writers_waiting > 0:
                self._cond.wait()
            self._readers += 1
            self._thread_reads[tid] = 1

    def release_shared(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer == tid:
                return
            depth = self._thread_reads.get(tid, 0)
            if depth <= 0:
                raise RuntimeError("release_shared called without matching acquire_shared")
            if depth > 1:
                self._thread_reads[tid] = depth - 1
                return
            del self._thread_reads[tid]
            self._readers -= 1
            if self._readers == 0:
                self._cond.notify_all()

    def acquire_exclusive(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer == tid:
                self._writer_depth += 1
                return
            if self._thread_reads.get(tid, 0) > 0:
                raise RuntimeError(
                    "Cannot acquire CUDA-graph capture lock while holding the CUDA work lock on the same thread"
                )
            self._writers_waiting += 1
            try:
                while self._writer is not None or self._readers > 0:
                    self._cond.wait()
            except BaseException:
                self._writers_waiting -= 1
                if self._writer is None and self._writers_waiting == 0:
                    self._cond.notify_all()
                raise
            self._writers_waiting -= 1
            self._writer = tid
            self._writer_depth = 1

    def release_exclusive(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer != tid or self._writer_depth <= 0:
                raise RuntimeError("release_exclusive called without matching acquire_exclusive")
            self._writer_depth -= 1
            if self._writer_depth == 0:
                self._writer = None
                self._cond.notify_all()


class _SharedContext:
    __slots__ = ("_lock",)

    def __init__(self, lock: _CaptureLock) -> None:
        self._lock = lock

    def __enter__(self) -> None:
        self._lock.acquire_shared()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._lock.release_shared()


class _ExclusiveContext:
    __slots__ = ("_lock",)

    def __init__(self, lock: _CaptureLock) -> None:
        self._lock = lock

    def __enter__(self) -> None:
        self._lock.acquire_exclusive()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._lock.release_exclusive()


_CAPTURE_LOCK = _CaptureLock()
_SHARED = _SharedContext(_CAPTURE_LOCK)
_EXCLUSIVE = _ExclusiveContext(_CAPTURE_LOCK)
_NOOP = contextlib.nullcontext()


def _is_cuda(device: str | torch.device | None) -> bool:
    if device is None:
        return False
    if isinstance(device, str):
        return device.startswith("cuda")
    return device.type == "cuda"


def cuda_work(device: str | torch.device | None) -> contextlib.AbstractContextManager[None]:
    """Context manager for non-capturing AIMNet CUDA work (no-op on CPU)."""
    return _SHARED if _is_cuda(device) else _NOOP


def cuda_capture() -> contextlib.AbstractContextManager[None]:
    """Context manager granting exclusive access for a CUDA-graph capture."""
    return _EXCLUSIVE
