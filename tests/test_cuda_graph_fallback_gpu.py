"""GPU checks of graph fallback warnings, padded-graph reuse validation, release and capture side effects."""

import collections
import ctypes
import gc
import types
import warnings

import pytest
import torch
import warp as wp
from conftest import CAFFEINE_FILE, load_mol

from aimnet.calculators import AIMNet2Calculator
from aimnet.calculators.cuda_graph import _capture, dense
from aimnet.calculators.cuda_graph import cache as cache_module

pytestmark = [pytest.mark.gpu, pytest.mark.weights]

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

WATER = [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.927297, 0.0]]


def _water(batch=None):
    coord = torch.tensor(WATER, device="cuda")
    numbers = torch.tensor([8, 1, 1], device="cuda")
    if batch is None:
        return {"coord": coord, "numbers": numbers, "charge": torch.zeros((), device="cuda")}
    shift = 0.01 * torch.arange(batch, device="cuda").view(batch, 1, 1)
    return {
        "coord": coord.expand(batch, 3, 3) + shift,
        "numbers": numbers.expand(batch, 3).contiguous(),
        "charge": torch.zeros(batch, device="cuda"),
    }


def _graph_warnings(record):
    return [str(w.message) for w in record if "CUDA-graph replay" in str(w.message)]


@pytest.fixture(scope="module")
def regular():
    return AIMNet2Calculator("aimnet2", device="cuda")


@pytest.fixture
def graph():
    calc = AIMNet2Calculator("aimnet2", device="cuda", cuda_graph=True)
    assert calc._cuda_graph is not None
    yield calc
    calc.clear_cuda_graphs()


def _assert_close(result, reference):
    for key in reference:
        torch.testing.assert_close(result[key], reference[key], atol=2e-4, rtol=2e-5)


def test_mol_idx_input_warns_once(graph, regular):
    data = {**_water(), "mol_idx": torch.zeros(3, dtype=torch.long, device="cuda")}
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        for _ in range(3):
            result = graph(dict(data), forces=True)
    assert _graph_warnings(record) == [
        "AIMNet2Calculator: CUDA-graph replay is not used (flattened mol_idx batch input (e.g. TorchSim)); "
        "the regular code path runs instead."
    ]
    assert record[0].filename == __file__
    assert not graph._cuda_graph._engines
    _assert_close(result, regular(dict(data), forces=True))


def test_hessian_request_warns_once(graph):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        for _ in range(2):
            graph(_water(), forces=True, hessian=True)
    assert len(_graph_warnings(record)) == 1
    assert "stress or Hessian" in _graph_warnings(record)[0]


def test_supported_calls_do_not_warn(graph):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        for _ in range(3):
            graph(_water(), forces=True)
    assert not _graph_warnings(record)
    assert len(graph._cuda_graph._engines) == 1


def test_padded_graph_reuse_is_validated_once_per_row_count(graph, regular, monkeypatch):
    cache = graph._cuda_graph
    for _ in range(2):  # captured on the second sighting
        graph(_water(4), forces=True)
    ((key, entry),) = cache._engines.items()
    assert key[1] == 4 and entry.rows == {4}
    references = []
    original = cache._reference
    monkeypatch.setattr(cache, "_reference", lambda *a, **k: references.append(1) or original(*a, **k))
    first = graph(_water(3), forces=True)  # reuses the 4-row graph with one filler row: checked once
    assert entry.rows == {3, 4} and len(references) == 1
    second = graph(_water(3), forces=True)
    assert len(references) == 1  # later reuses replay without a regular reference
    reference = regular(_water(3), forces=True)
    _assert_close(first, reference)
    _assert_close(second, reference)


def test_failed_reuse_check_falls_back_to_the_regular_result(graph, regular, monkeypatch):
    cache = graph._cuda_graph
    for _ in range(2):
        graph(_water(4), forces=True)
    ((key, entry),) = cache._engines.items()

    def disagree(*args, **kwargs):
        raise RuntimeError("captured engine disagrees with the regular path: forces 1.00e+00 eV/A")

    with monkeypatch.context() as patch:
        patch.setattr(cache, "_compare", disagree)
        with pytest.warns(RuntimeWarning, match="disagrees") as record:
            result = graph(_water(3), forces=True)
    assert record[0].filename == __file__  # attributed to the caller, not to aimnet internals
    _assert_close(result, regular(_water(3), forces=True))
    # Only the reusing row count is affected: the validated 4-row graph keeps serving 4-row batches.
    assert cache._engines.get(key) is entry and 3 not in entry.rows
    launches = []
    original = entry.runner.launch
    monkeypatch.setattr(entry.runner, "launch", lambda *a: launches.append(1) or original(*a))
    _assert_close(graph(_water(4), forces=True), regular(_water(4), forces=True))
    assert launches == [1]
    # 3-row batches no longer reuse the 4-row graph; they stay regular until they earn their own capture.
    graph(_water(3), forces=True)
    assert launches == [1]


def test_clear_cuda_graphs_releases_the_pool(graph):
    for _ in range(2):
        graph(_water(), forces=True)
    stats = graph._cuda_graph.memory_stats()
    assert stats["engines"] == 1 and stats["pool_alive"] == 1
    graph.clear_cuda_graphs()
    stats = graph._cuda_graph.memory_stats()
    assert stats["engines"] == 0 and stats["pool_alive"] == 0 and stats["pool_reserved"] == 0
    for _ in range(2):  # captured again afterwards
        graph(_water(), forces=True)
    assert len(graph._cuda_graph._engines) == 1


def test_clear_cuda_graphs_is_a_no_op_without_graphs(regular):
    regular.clear_cuda_graphs()


@pytest.mark.parametrize("outlive", [False, True])
def test_warm_up_keeps_blas_workspaces_out_of_reach_of_other_graphs(monkeypatch, outlive):
    """Where destroying a graph frees the workspaces of its stream, that stream is not used before the capture: they
    are allocated in the graph pool. On torch 2.10 and 2.11 they outlive every graph, so the warm-up allocates them in
    the regular pool. Ordering is stream-scoped, never a device sync."""
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: calls.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: calls.append("empty_cache"))
    monkeypatch.setattr(_capture, "_workspaces_outlive_graphs", lambda version: outlive)
    x = torch.ones(4, device="cuda")
    caller, stream = torch.cuda.current_stream(), _capture.acquire_stream(x.device)
    used = []
    _capture.warm_up(lambda t: used.append(torch.cuda.current_stream()), x, 2, stream)
    assert used == [stream if outlive else caller] * 2
    assert calls == (["empty_cache"] if outlive else [])
    assert torch.cuda.current_stream() == caller


def test_capture_streams_are_exclusive_and_reused_only_without_workspaces(monkeypatch):
    """No two pools share a stream, nor does a pool share one with ``torch.cuda.Stream()``, which returns the same few
    streams again and again. The stream of a retired pool is taken over once nothing is allocated in that pool."""
    monkeypatch.setattr(_capture, "_RETIRED_STREAMS", collections.defaultdict(collections.deque))
    device = torch.device("cuda")
    generations = [cache_module._Generation(device) for _ in range(40)]
    owned = {generation.stream.cuda_stream for generation in generations}
    assert len(owned) == 40
    assert not owned & {torch.cuda.Stream().cuda_stream for _ in range(100)}
    # Work for the device's default stream is allowed while a pool's stream is captured, as it is for a stream of
    # PyTorch. PyTorch 2.12 needs that in every capture; a blocking stream would refuse it.
    default, x = torch.cuda.default_stream(), torch.ones(4, device="cuda")
    with torch.cuda.graph(torch.cuda.CUDAGraph(), pool=generations[0].id, stream=generations[0].stream):
        x.add_(1)
        default.record_event()

    first, second = generations[:2]
    streams = first.stream.cuda_stream, second.stream.cuda_stream
    with torch.cuda.use_mem_pool(first.pool):
        left_over = torch.ones(1 << 20, device="cuda")  # as a workspace that a failed capture leaves behind
    first.retire()
    with pytest.raises(RuntimeError, match="retired"):
        _ = first.stream
    third = cache_module._Generation(device)
    assert third.stream.cuda_stream not in owned
    del left_over
    assert cache_module._Generation(device).stream.cuda_stream == streams[0]
    del generations[:2], second  # deleted without ``retire``, as with its calculator
    gc.collect()
    reused = {cache_module._Generation(device).stream.cuda_stream for _ in range(2)}
    assert streams[1] in reused


@pytest.mark.parametrize("fault", ["no-library", "no-symbol", "create-fails"])
def test_no_capture_stream_falls_back_to_the_regular_path(graph, regular, monkeypatch, fault):
    """Without a stream from the CUDA driver nothing is captured: regular results, one warning, no pool left. Another
    layout is captured once the driver answers again."""
    load = ctypes.CDLL
    functions = {"cuCtxPushCurrent_v2": lambda *a: 0, "cuCtxPopCurrent_v2": lambda *a: 0}
    if fault == "create-fails":
        functions["cuStreamCreate"] = lambda *a: 2  # out of memory

    def faulty_load(name, *args, **kwargs):
        if name not in ("libcuda.so.1", "nvcuda.dll"):
            return load(name, *args, **kwargs)
        if fault == "no-library":
            raise OSError(f"{name}: cannot open shared object file")
        return types.SimpleNamespace(**functions)

    cache = graph._cuda_graph
    monkeypatch.setattr(_capture, "_RETIRED_STREAMS", collections.defaultdict(collections.deque))
    layouts = _water(), _water(2)
    references = [regular(dict(data), forces=True) for data in layouts]
    with monkeypatch.context() as patch, warnings.catch_warnings(record=True) as record:
        patch.setattr(ctypes, "CDLL", faulty_load)
        warnings.simplefilter("always")
        for data, reference in zip(layouts, references, strict=True):
            for _ in range(3):
                _assert_close(graph(dict(data), forces=True), reference)
    (message,) = _graph_warnings(record)
    expected = {"no-library": "cannot open", "no-symbol": "cuStreamCreate", "create-fails": "CUDA driver error 2"}
    assert expected[fault] in message and "using the regular code path" in message
    (warning,) = (w for w in record if str(w.message) == message)
    assert warning.category is RuntimeWarning and warning.filename == __file__
    assert cache.captures == 0 and not cache._engines and cache._gen is None
    for _ in range(3):
        result = graph(_water(3), forces=True)
    assert cache.captures == 1 and len(cache._engines) == 1
    _assert_close(result, regular(_water(3), forces=True))


def _warp_releases_memory():
    """Whether Warp frees device memory now; it postpones every release while it believes a capture is in progress."""
    device = wp.get_device("cuda")
    wp.synchronize_device(device)
    before = wp.get_mempool_used_mem_current(device)
    array = wp.empty(1 << 20, dtype=wp.float32, device=device)
    held = wp.get_mempool_used_mem_current(device)
    del array
    wp.synchronize_device(device)
    return held > before and wp.get_mempool_used_mem_current(device) == before


@pytest.mark.parametrize("fault", ["body", "warp_begin", "warp_end", "stream_forgotten"])
def test_failed_capture_falls_back_and_leaves_no_capture_open(graph, regular, monkeypatch, fault):
    """A graph whose Warp kernels are not retained is never used: the layout stays on the regular path, the caller's
    streams are restored, and Warp does not keep postponing its releases."""
    if not wp.get_device("cuda").is_mempool_enabled:
        pytest.skip("Warp's memory pool is disabled")
    forward = dense.StaticDenseAIMNet2.forward

    def fail(*args, **kwargs):
        raise RuntimeError(f"injected {fault}")

    def faulty_forward(self, coord):
        out = forward(self, coord)
        if torch.cuda.is_current_stream_capturing():
            if fault == "body":
                fail()
            wp.stream_from_torch(torch.cuda.current_stream())  # released at once: Warp forgets the capture stream
        return out

    if fault == "warp_begin":
        monkeypatch.setattr(wp, "capture_begin", fail)
    elif fault == "warp_end":
        capture_end = wp.capture_end
        monkeypatch.setattr(wp, "capture_end", lambda *a, **k: (capture_end(*a, **k), fail()))
    else:
        monkeypatch.setattr(dense.StaticDenseAIMNet2, "forward", faulty_forward)
    streams = torch.cuda.current_stream(), wp.get_stream("cuda")
    graph(_water(), forces=True)
    expected = "CUDA graph capture failed" if fault == "stream_forgotten" else f"injected {fault}"
    with pytest.warns(RuntimeWarning, match=expected):
        result = graph(_water(), forces=True)
    _assert_close(result, regular(_water(), forces=True))
    assert not graph._cuda_graph._engines
    assert (torch.cuda.current_stream(), wp.get_stream("cuda")) == streams
    assert _warp_releases_memory()
    monkeypatch.undo()
    for _ in range(2):  # another layout is captured afterwards
        result = graph(_water(2), forces=True)
    assert len(graph._cuda_graph._engines) == 1
    _assert_close(result, regular(_water(2), forces=True))


def test_kernel_stream_for_a_device_without_an_index():
    """``torch.device("cuda")`` names the current device; Warp needs the index, which the stream has."""
    from aimnet.kernels.conv_sv_2d_sp_wp import _get_stream

    assert _get_stream(torch.device("cuda")).cuda_stream == torch.cuda.current_stream().cuda_stream
    side = torch.cuda.Stream()
    with torch.cuda.stream(side), wp.ScopedStream(wp.stream_from_torch(side), sync_enter=False):
        # Warp's current stream is reused while it is PyTorch's current one
        assert _get_stream(torch.device("cuda")) is wp.get_stream("cuda")


def _caffeine_batch(rows, shift):
    molecule = load_mol(CAFFEINE_FILE)
    coord = torch.as_tensor(molecule["coord"], dtype=torch.float32, device="cuda")
    numbers = torch.as_tensor(molecule["numbers"], device="cuda")
    offsets = shift * torch.sin(torch.arange(rows * coord.numel(), device="cuda", dtype=torch.float32))
    return {
        "coord": coord.expand(rows, *coord.shape) + offsets.reshape(rows, *coord.shape),
        "numbers": numbers.expand(rows, -1).contiguous(),
        "charge": torch.zeros(rows, device="cuda"),
    }


def test_replays_from_two_streams_are_ordered():
    """Graphs share one memory pool and static input buffers: a replay launched on another stream must wait for the
    previous one. Both streams start after the same GPU delay, so without ordering the replays overlap."""
    graph = AIMNet2Calculator("aimnet2", device="cuda", cuda_graph=True)
    try:
        data_a, data_b = _caffeine_batch(64, 0.02), _caffeine_batch(64, -0.03)
        for _ in range(2):
            graph(data_a, forces=True, validate_species=False)
        assert len(graph._cuda_graph._engines) == 1
        expected_a = graph(data_a, forces=True, validate_species=False)
        expected_b = graph(data_b, forces=True, validate_species=False)
        torch.cuda.synchronize()
        streams = torch.cuda.Stream(), torch.cuda.Stream()
        delay = int(5e7)  # GPU cycles (~20 ms): longer than enqueueing both calls on the host
        for _ in range(4):
            outputs = []
            for stream, data in zip(streams, (data_a, data_b), strict=True):
                with torch.cuda.stream(stream):
                    torch.cuda._sleep(delay)
                    outputs.append(graph(data, forces=True, validate_species=False))
            torch.cuda.synchronize()  # also proves the cross-stream waits cannot deadlock
            for actual, expected in zip(outputs, (expected_a, expected_b), strict=True):
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key], atol=1e-5, rtol=1e-6)
    finally:
        graph.clear_cuda_graphs()
