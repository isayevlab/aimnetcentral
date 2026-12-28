"""The stream on which the engines of this package are warmed up and captured."""

from __future__ import annotations

import contextlib
import threading
import warnings

import torch

_STREAMS: dict[int, torch.cuda.Stream] = {}
_STREAMS_LOCK = threading.Lock()


def capture_stream(device: torch.device) -> torch.cuda.Stream:
    """One side stream per device, shared by every warm-up and capture (thread-safe creation).

    PyTorch keeps a cuBLAS workspace per (handle, stream) for the life of the process. Warming up on the capture
    stream allocates it there, in the regular allocator pool; a capture on a stream without a workspace allocates it
    inside the graph's pool, where it keeps a segment reserved after every graph of the pool is gone (measured: 42 MiB
    of a released pool). One shared stream also avoids a new workspace per capture, which a fresh warm-up stream per
    capture costs."""
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    with _STREAMS_LOCK:
        stream = _STREAMS.get(index)
        if stream is None:
            stream = _STREAMS[index] = torch.cuda.Stream(device=index)
    return stream


def warm_up(fn, x: torch.Tensor, warmup: int) -> torch.cuda.Stream:
    """``fn(x)`` ``warmup`` times on the capture stream, which is returned for the capture.

    Blocks cached for other streams cannot serve this stream, so they are returned to the device first (as
    ``torch.cuda.graph`` does before capturing): the warm-up's memory does not stack on the regular path's cache
    (measured, shrinking 64 -> 1 batch: peak reserved 1904 MiB without this, 1508 MiB with it). This is the same
    process-wide ``empty_cache`` the capture that follows performs anyway, once per new layout. Ordering is
    stream-scoped: the capture stream waits for the caller's stream before the warm-up and the caller's stream waits
    for the warm-up after it; the device-wide synchronize is left to ``torch.cuda.graph``, which does it per capture."""
    stream = capture_stream(x.device)
    torch.cuda.empty_cache()
    stream.wait_stream(torch.cuda.current_stream(x.device))
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn(x)
    torch.cuda.current_stream(x.device).wait_stream(stream)
    return stream


def _end_warp_capture(wp, wp_stream, stream: torch.cuda.Stream):
    """``wp.capture_end``, which tries not to leave Warp believing that a capture is still in progress.

    Warp forgets a stream as soon as any wrapper of it is released, and then cannot end the capture started on it. It
    would postpone every later release of its memory and kernel modules until the process exits. Announcing the same
    capture again lets it end; its record of the launches is lost either way, so the error is still raised. If the
    capture itself is no longer valid, Warp refuses the second announcement too, and a warning says what that costs."""
    try:
        return wp.capture_end(stream=wp_stream)
    except Exception:
        try:
            again = wp.stream_from_torch(stream)
            wp.capture_begin(stream=again, external=True, capture_mode=wp.CaptureMode.GLOBAL)
            wp.capture_end(stream=again)
        except Exception:
            warnings.warn(
                "Warp could not close its record of a failed CUDA-graph capture. Until this process exits, Warp "
                "keeps the device memory and kernel modules that it would otherwise release. Results are not "
                "affected.",
                RuntimeWarning,
                stacklevel=2,
            )
        raise


@contextlib.contextmanager
def capture(runner, pool, stream: torch.cuda.Stream):
    """``torch.cuda.graph`` on ``stream`` into ``runner.g``; Warp kernels launched inside stay loaded with the graph.

    A captured graph holds raw pointers into the CUDA code of every Warp kernel it launches. Warp unloads that code
    when the kernel's module is rebuilt (a kernel variant registered later changes the module) unless a capture it
    knows about retains it, and a replay then runs freed code: wrong numbers or a CUDA error. Announcing the capture
    to Warp (``external=True``: PyTorch begins and ends it) makes every launch register its module with the returned
    ``warp.Graph``, which is kept on the runner for as long as the graph can be replayed. Any failure raises, so a
    graph whose kernels are not retained is never replayed."""
    import warp as wp

    # The stream is wrapped before the capture begins: Warp's first use of a device allocates, which a capture forbids.
    # It is Warp's current stream for the whole capture, so that kernel launches reuse this wrapper; a second one
    # would drop Warp's record of the capture when released.
    wp_stream = wp.stream_from_torch(stream)
    with (
        torch.cuda.stream(torch.cuda.current_stream(stream.device)),  # torch.cuda.graph keeps its stream if it fails
        wp.ScopedStream(wp_stream, sync_enter=False),
        torch.cuda.graph(runner.g, pool=pool, stream=stream),
    ):
        wp.capture_begin(stream=wp_stream, external=True, capture_mode=wp.CaptureMode.GLOBAL)
        try:
            yield
        except BaseException:
            with contextlib.suppress(Exception):  # the body's error is the one to report
                _end_warp_capture(wp, wp_stream, stream)
            raise
        runner.warp_graph = _end_warp_capture(wp, wp_stream, stream)
