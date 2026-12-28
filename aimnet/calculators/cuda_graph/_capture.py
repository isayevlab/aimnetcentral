"""The streams on which the graphs of this package are captured, and the capture itself."""

from __future__ import annotations

import collections
import contextlib
import ctypes
import re
import sys
import warnings
from collections.abc import Mapping
from typing import Any

import torch

from .._cuda_lock import cuda_capture, cuda_work

# Streams of retired graph pools, per device: (stream, id of the pool it captured into).
_RETIRED_STREAMS: collections.defaultdict[int, collections.deque] = collections.defaultdict(collections.deque)


def _workspaces_outlive_graphs(version: str) -> bool:
    """Whether this PyTorch keeps a stream's cuBLAS workspaces when a graph captured on the stream is destroyed.

    True for 2.10 and 2.11, where only a process-wide ``torch._C._cuda_clearCublasWorkspaces()`` frees them (see
    ``warm_up``). Since 2.12 ``CUDAGraph::reset`` frees them, and 2.15 caches them only with
    ``TORCH_CUBLAS_WORKSPACE_CACHE=1``; by default its captures take them from the graph pool like any tensor. An
    unreadable version counts as newer, which is the safe answer: taken for an old one, a new version would crash; the
    reverse only pins some memory."""
    match = re.match(r"(\d+)\.(\d+)", version)
    return match is not None and (int(match[1]), int(match[2])) < (2, 12)


def compiled_forward_invalidates_graphs(compile_kwargs: Mapping[str, Any] | None) -> bool:
    """Whether a calculator's own ``torch.compile`` forward would invalidate the graphs the calculator caches.

    ``compile_kwargs``: the arguments of ``torch.compile``, None without compilation. True on torch 2.10 and 2.11 (see
    ``warm_up``) when the compiled code records CUDA graphs. The setting is resolved as the Inductor backend does it:
    from the options, or else the mode (``reduce-overhead`` and ``max-autotune`` turn it on), or else the global
    configuration (``TORCHINDUCTOR_CUDAGRAPHS``). A backend passed as a callable is not inspected."""
    if compile_kwargs is None or not _workspaces_outlive_graphs(torch.__version__):
        return False
    backend = compile_kwargs.get("backend", "inductor")
    if backend != "inductor":
        return backend == "cudagraphs"
    from torch._inductor import config, list_mode_options

    mode = compile_kwargs.get("mode")
    settings = {**(list_mode_options(mode) if mode else {}), **(compile_kwargs.get("options") or {})}
    return bool(settings.get("triton.cudagraphs", config.triton.cudagraphs))


def _create_stream(index: int) -> torch.cuda.Stream:
    """A new non-blocking stream that nothing else in the process has a handle to.

    Neither library offers one. ``torch.cuda.Stream()`` returns one of 32 streams per device in turn, so another user
    of the same stream would bring the shared workspaces back (see ``acquire_stream``). ``warp.Stream`` is blocking:
    no work may be sent to the device's default stream while such a stream is captured, which torch 2.12 does."""
    import warp as wp

    non_blocking = 1  # CU_STREAM_NON_BLOCKING
    driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    context = ctypes.c_void_p(wp.device_from_torch(torch.device("cuda", index)).context)
    stream = ctypes.c_void_p()
    error = driver.cuCtxPushCurrent_v2(context)
    if error == 0:
        try:
            error = driver.cuStreamCreate(ctypes.byref(stream), non_blocking)
        finally:
            driver.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
    if error != 0:
        raise RuntimeError(f"no CUDA stream could be created for the capture (CUDA driver error {error})")
    return torch.cuda.ExternalStream(stream.value, device=index)


def acquire_stream(device: torch.device) -> torch.cuda.Stream:
    """A stream for the captures of one graph pool, used by nothing else until ``release_stream``.

    A captured graph contains the address of the cuBLAS workspace that PyTorch keeps for each (handle, stream) pair,
    two blocks of 8.1 MiB on an L40S (one for the calling thread, one for the autograd thread; the PyTorch 2.14 source
    sets 32 MiB each for Hopper and Blackwell GPUs). Since torch 2.12, destroying a graph frees the workspaces of its capture stream, whichever other graphs were captured there. The
    blocks go back to the pool they came from:

    * to the regular pool: the next ``torch.cuda.empty_cache()`` unmaps them, and the next replay of any other graph of
      that stream fails with an illegal memory access or, if the addresses are in use again, overwrites another tensor
      without an error. One capture stream per device, warmed up before its first capture, did that to all
      graph-enabled calculators of the process (#184);
    * to the graph pool: they stay mapped for as long as the pool has an owner (one exception below), and later
      captures into the pool may use them. Graphs of one pool are never replayed concurrently, so this is the sharing
      of intermediates that the pool exists for.

    The exception holds for all memory the graphs of a pool share, not only for workspaces. With ``max_split_size_mb``
    set in ``PYTORCH_ALLOC_CONF`` (or its older name ``PYTORCH_CUDA_ALLOC_CONF``), a later capture into the pool that
    finds no free device memory makes the allocator return free blocks of the pool to the device and try again
    (``release_available_cached_blocks`` in ``CUDACachingAllocator.cpp``, read for torch 2.14.1). It takes blocks of
    the capture stream of at least that size,
    which are never split, outside expandable segments, whether or not the pool has an owner. If the second attempt
    succeeds, nothing is raised, and the earlier graphs of the pool refer to unmapped memory. The option is off by
    default.

    Hence each pool has its own stream, and no cuBLAS call runs on it outside a capture (see ``warm_up``): the
    workspaces are allocated by the first capture, inside the pool, and counted with it. A stream per graph would be
    safe as well, but the allocator reuses a block only on the stream that allocated it, so the graphs could not share
    the pool (measured, torch 2.14.1, 96 atoms, batch shrinking 64 -> 1: 4879 MiB retained by eleven graphs instead of
    1257 MiB; four 300-atom layouts: 300 MiB instead of 76 MiB).

    Streams are never destroyed (cuBLAS handles and the allocator may still refer to them). The stream of a retired pool is reused once nothing is
    allocated in that pool, which proves that none of its workspaces is left (a capture that failed on torch 2.12 or
    2.13 leaves them behind; its stream is not used again)."""
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    retired = _RETIRED_STREAMS[index]
    with cuda_work(device):
        if retired:
            in_use = {
                tuple(segment.get("segment_pool_id", ()))
                for segment in torch.cuda.memory_snapshot()
                if any(block["state"] != "inactive" for block in segment["blocks"])
            }
            for _ in range(len(retired)):  # no lock: ``release_stream`` may run in a finalizer at any point
                try:
                    stream, pool_id = retired.popleft()
                except IndexError:
                    break
                if pool_id not in in_use:
                    return stream
                retired.append((stream, pool_id))
        return _create_stream(index)


def release_stream(stream: torch.cuda.Stream, pool_id: tuple[int, int]) -> None:
    """Return a stream whose pool ``pool_id`` gets no further captures (its graphs may still exist)."""
    _RETIRED_STREAMS[stream.device.index].append((stream, tuple(pool_id)))


def warm_up(fn, x: torch.Tensor, warmup: int, stream: torch.cuda.Stream) -> None:
    """``fn(x)`` ``warmup`` times before its capture on ``stream``.

    It creates what a capture must not create (cuBLAS handles, Warp and Triton kernels) and runs on the caller's
    stream, not on ``stream``, whose cuBLAS workspaces have to come from the graph pool (see ``acquire_stream``). It
    reuses the blocks that the regular path left cached for the caller's stream (measured as above: peak reserved
    2636 MiB, against 2902 MiB when it ran on the capture stream after an ``empty_cache``).

    On torch 2.10 and 2.11 destroying a graph does not free a workspace, so in the graph pool it would keep a released
    pool reserved (measured: 42 MiB). There the warm-up does run on ``stream``: its workspaces are allocated in the
    regular pool, once per stream, and no graph can free them. ``torch._C._cuda_clearCublasWorkspaces()`` can: it frees
    the workspaces of every stream of the process, and ``torch.compile`` calls it around each of its own CUDA-graph
    recordings (``mode="reduce-overhead"`` or ``"max-autotune"``). The next ``empty_cache()`` then unmaps them, and all
    cached graphs are invalid: a replay overwrites memory that others use by now, or ends in a fatal CUDA error. A
    calculator compiled in such a mode gets no graphs on these versions (``compiled_forward_invalidates_graphs``).
    Other compiled models of the process are not detected; ``docs/cuda_graph.md`` warns about them. From torch 2.12 on
    the workspaces are blocks of the graph pool, which that call leaves reserved."""
    if not _workspaces_outlive_graphs(torch.__version__):
        for _ in range(warmup):
            fn(x)
        return
    # Blocks cached for the caller's stream cannot serve ``stream``: return them first, so that they do not add up.
    torch.cuda.empty_cache()
    stream.wait_stream(torch.cuda.current_stream(x.device))
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn(x)
    torch.cuda.current_stream(x.device).wait_stream(stream)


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
def capture(runner, pool):
    """``torch.cuda.graph`` on ``pool.stream`` into ``runner.g`` and ``pool.id``; Warp kernels launched inside stay loaded with the graph.

    A captured graph holds raw pointers into the CUDA code of every Warp kernel it launches. Warp unloads that code
    when the kernel's module is rebuilt (a kernel variant registered later changes the module) unless a capture it
    knows about retains it, and a replay then runs freed code: wrong numbers or a CUDA error. Announcing the capture
    to Warp (``external=True``: PyTorch begins and ends it) makes every launch register its module with the returned
    ``warp.Graph``, which is kept on the runner for as long as the graph can be replayed. Any failure raises, so a
    graph whose kernels are not retained is never replayed."""
    import warp as wp

    stream = pool.stream
    # Serialize against other AIMNet GPU calls while global capture mode and Warp's device-wide stream are active.
    with cuda_capture():
        # The stream is wrapped before the capture begins: Warp's first use of a device allocates, which a capture forbids.
        # It is Warp's current stream for the whole capture, so that kernel launches reuse this wrapper; a second one
        # would drop Warp's record of the capture when released.
        wp_stream = wp.stream_from_torch(stream)
        with (
            torch.cuda.stream(
                torch.cuda.current_stream(stream.device)
            ),  # torch.cuda.graph keeps its stream if it fails
            wp.ScopedStream(wp_stream, sync_enter=False),
            torch.cuda.graph(runner.g, pool=pool.id, stream=stream),
        ):
            wp.capture_begin(stream=wp_stream, external=True, capture_mode=wp.CaptureMode.GLOBAL)
            try:
                yield
            except BaseException:
                with contextlib.suppress(Exception):  # the body's error is the one to report
                    _end_warp_capture(wp, wp_stream, stream)
                raise
            runner.warp_graph = _end_warp_capture(wp, wp_stream, stream)
