"""Requested CUDA-graph replay that cannot apply warns once per calculator and reason (no silent no-ops).

These tests run without a GPU: the calculator is CUDA-labelled with a stub model, as in ``test_cuda_graph_opt_in``,
and the dependency, platform and hardware probes are monkeypatched.
"""

import collections
import ctypes
import sys
import types
import warnings

import pytest
import torch

import aimnet.calculators._graph_options as graph_options
import aimnet.calculators.calculator as calculator_module
from aimnet.calculators import AIMNet2Calculator
from aimnet.calculators.cuda_graph import _capture
from aimnet.calculators.cuda_graph import cache as cache_module
from aimnet.kernels import triton_support

GOOD_VERSIONS = {"nvalchemi-toolkit-ops": "0.5.0", "warp-lang": "1.16.0"}


@pytest.fixture
def stub_model(monkeypatch):
    model = torch.nn.Identity()
    monkeypatch.setattr(calculator_module, "resolve_model", lambda *args, **kwargs: (model, None, 5.0))
    monkeypatch.setattr(graph_options, "installed_versions", lambda: dict(GOOD_VERSIONS))
    monkeypatch.setattr(torch.version, "hip", None)
    return model


def _graph_warnings(record):
    return [str(w.message) for w in record if "CUDA-graph replay is not used" in str(w.message)]


@pytest.mark.parametrize(
    ("versions", "names"),
    [
        ({"nvalchemi-toolkit-ops": "0.4.1", "warp-lang": "1.16.0"}, ["nvalchemi-toolkit-ops 0.4.1"]),
        ({"nvalchemi-toolkit-ops": "0.5.0", "warp-lang": "1.15.0"}, ["warp-lang 1.15.0"]),
        ({"nvalchemi-toolkit-ops": None, "warp-lang": "1.13"}, ["nvalchemi-toolkit-ops unknown", "warp-lang 1.13"]),
    ],
)
def test_old_dependencies_refuse_capture(monkeypatch, stub_model, versions, names):
    monkeypatch.setattr(graph_options, "installed_versions", lambda: dict(versions))
    with pytest.warns(UserWarning, match="CUDA-graph replay is not used") as record:
        calc = AIMNet2Calculator(stub_model, device="cuda", cuda_graph=True)
    assert calc._cuda_graph is None
    (message,) = _graph_warnings(record)
    for name in names:
        assert name in message
    assert "nvalchemi-toolkit-ops>=0.5.0" in message  # names the fix


_NVALCHEMI_CASES = [
    ("0.5.0", True),
    ("0.5", True),
    ("0.5.0.post1", True),
    ("0.5.0+cu12", True),
    ("0.5.1.dev0", True),  # a development build of a later release
    ("0.6.0.dev1", True),
    ("1.0", True),
    ("1!0.1", True),  # epochs order first
    ("0.4.9", False),
    ("0.5.0rc1", False),  # pre-releases and development builds of the threshold precede it
    ("0.5.0b2", False),
    ("0.5.0a1", False),
    ("0.5.0.dev3", False),
    ("0.5.0-rc.1", False),
    ("garbage", False),
]
_WARP_CASES = [
    ("1.16.0", True),
    ("1.16", True),
    ("1.18.0", True),
    ("1.16.0.post2", True),
    ("1.15.9", False),
    ("1.16.0rc2", False),
    ("1.16.0.dev20260101", False),
]


@pytest.mark.parametrize(
    ("package", "text", "ok"),
    [("nvalchemi-toolkit-ops", *case) for case in _NVALCHEMI_CASES] + [("warp-lang", *case) for case in _WARP_CASES],
)
def test_dependency_threshold_parsing(monkeypatch, package, text, ok):
    versions = {"nvalchemi-toolkit-ops": "0.5.0", "warp-lang": "1.16.0", package: text}
    monkeypatch.setattr(graph_options, "installed_versions", lambda: dict(versions))
    assert (graph_options.cuda_graph_dependency_problem() is None) is ok, text


def test_rocm_refuses_capture(monkeypatch, stub_model):
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    with pytest.warns(UserWarning, match="ROCm"):
        calc = AIMNet2Calculator(stub_model, device="cuda", cuda_graph=True)
    assert calc._cuda_graph is None


def test_cpu_device_warns(stub_model):
    with pytest.warns(UserWarning, match="runs on cpu, not CUDA"):
        calc = AIMNet2Calculator(stub_model, device="cpu", cuda_graph=True)
    assert calc._cuda_graph is None


def test_deterministic_warns_at_construction(stub_model):
    with pytest.warns(UserWarning, match=r"deterministic=True") as record:
        calc = AIMNet2Calculator(stub_model, device="cuda", cuda_graph=True, deterministic=True)
    assert calc._cuda_graph is None
    assert len(_graph_warnings(record)) == 1


def test_unsupported_model_warns_at_construction(stub_model):
    with pytest.warns(UserWarning, match="unsupported model"):
        calc = AIMNet2Calculator(stub_model, device="cuda", cuda_graph=True)
    assert calc._cuda_graph is None


def test_disabled_graphs_do_not_warn(stub_model):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        AIMNet2Calculator(stub_model, device="cuda", cuda_graph=False)
        AIMNet2Calculator(stub_model, device="cpu")
    assert not _graph_warnings(record)


def test_fallback_warning_is_once_per_reason(stub_model):
    calc = AIMNet2Calculator(stub_model, device="cpu")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        for _ in range(3):
            calc._warn_cuda_graph_fallback("reason A")
        calc._warn_cuda_graph_fallback("reason B")
    assert _graph_warnings(record) == [
        "AIMNet2Calculator: CUDA-graph replay is not used (reason A); the regular code path runs instead.",
        "AIMNet2Calculator: CUDA-graph replay is not used (reason B); the regular code path runs instead.",
    ]
    assert record[0].filename == __file__  # attributed to the caller, not to aimnet internals


def _bare_cache(warned):
    """A cache whose dispatch is reached without a model: only the input checks run before the warning."""
    cache = object.__new__(cache_module.CUDAGraphCache)
    cache._checking = False
    cache._calc = types.SimpleNamespace(_warn_cuda_graph_fallback=warned.append)
    return cache


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"mol_idx": torch.zeros(3, dtype=torch.long)}, "mol_idx"),
        ({"cell": torch.eye(3)}, "periodic cell"),
        ({"nbmat": torch.zeros(3, 2, dtype=torch.long)}, "nbmat"),
    ],
)
def test_call_level_input_reasons(extra, reason):
    warned = []
    cache = _bare_cache(warned)
    data = {"coord": torch.zeros(3, 3), "numbers": torch.ones(3, dtype=torch.long), "charge": 0.0, **extra}
    assert cache.eval(data, forces=True, validate_species=False) is None
    assert len(warned) == 1 and reason in warned[0]


def test_call_level_requires_grad_reason():
    warned = []
    cache = _bare_cache(warned)
    data = {"coord": torch.zeros(3, 3, requires_grad=True), "numbers": torch.ones(3, dtype=torch.long), "charge": 0.0}
    assert cache.eval(data, forces=True, validate_species=False) is None
    assert warned == ["input tensors require grad"]


def test_internal_reference_call_does_not_warn():
    warned = []
    cache = _bare_cache(warned)
    cache._checking = True
    data = {"coord": torch.zeros(3, 3), "numbers": torch.ones(3, dtype=torch.long), "charge": 0.0, "mol_idx": None}
    assert cache.eval(data, forces=True, validate_species=False) is None
    assert warned == []


def test_compile_warning_only_when_graphs_are_used(monkeypatch, stub_model):
    """With old dependencies replay is refused: the user must not also be told that replays bypass the compiler."""
    old = {"nvalchemi-toolkit-ops": "0.4.1", "warp-lang": "1.16"}
    monkeypatch.setattr(graph_options, "installed_versions", lambda: dict(old))
    with pytest.warns(UserWarning) as record:
        AIMNet2Calculator(stub_model, device="cuda", compile_model=True, cuda_graph=True)
    messages = [str(w.message) for w in record]
    assert any("CUDA-graph replay is not used" in m for m in messages)
    assert not any("compile_model=True with cuda_graph=True" in m for m in messages)


def test_compile_precedence_warnings(monkeypatch, stub_model):
    backend = object()  # a cache that applies, without capturing anything
    monkeypatch.setattr(cache_module.CUDAGraphCache, "create", classmethod(lambda cls, calc, **kwargs: backend))
    with pytest.warns(UserWarning) as record:
        AIMNet2Calculator(stub_model, device="cuda", compile_model=True, cuda_graph=True, inference_kernels=True)
    messages = [str(w.message) for w in record]
    assert any("compile_model=True with cuda_graph=True" in m for m in messages)
    assert any("inference_kernels=True has no effect on compiled calls" in m for m in messages)


@pytest.mark.parametrize(
    ("compile_kwargs", "globally", "records"),
    [
        ({"mode": "reduce-overhead"}, False, True),
        ({"mode": "max-autotune"}, False, True),
        ({"options": {"triton.cudagraphs": True}}, False, True),
        ({"backend": "cudagraphs"}, False, True),
        ({}, True, True),
        ({"mode": "max-autotune-no-cudagraphs"}, True, True),  # the mode leaves the global setting alone
        ({}, False, False),
        (None, False, False),
        ({"mode": "default"}, False, False),
        ({"mode": "max-autotune-no-cudagraphs"}, False, False),
        ({"options": {"triton.cudagraphs": False}}, True, False),
        ({"backend": "aot_eager"}, True, False),
    ],
)
@pytest.mark.parametrize("old_torch", [True, False], ids=["torch-2.11", "torch-2.12"])
def test_compile_modes_that_record_graphs_refuse_replay_on_old_torch(
    monkeypatch, stub_model, compile_kwargs, globally, records, old_torch
):
    """Before torch 2.12 the compiled forward would invalidate the calculator's own graphs: warn once, keep it
    compiled, never capture. Later versions and other compile modes keep replay."""
    from torch._inductor import config

    outlive = _capture._workspaces_outlive_graphs
    version = "2.11.0" if old_torch else "2.12.0"
    monkeypatch.setattr(_capture, "_workspaces_outlive_graphs", lambda _: outlive(version))
    monkeypatch.setattr(config.triton, "cudagraphs", globally)
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: model)
    # The stub passes for a supported model, so that only the compile mode can refuse it.
    monkeypatch.setattr(cache_module, "check_dense_model", lambda model: None)
    monkeypatch.setattr(cache_module, "check_sparse_model", lambda model, pool: None)
    monkeypatch.setattr(cache_module.ModelContract, "snapshot", lambda self: ())
    with pytest.warns(UserWarning) as record:
        calc = AIMNet2Calculator(
            stub_model, device="cuda", compile_model=True, compile_kwargs=compile_kwargs, cuda_graph=True
        )
    assert calc._compiled_forward is not None
    refused = _graph_warnings(record)
    precedence = [w for w in record if "compile_model=True with cuda_graph=True" in str(w.message)]
    if records and old_torch:
        assert calc._cuda_graph is None and not precedence
        assert len(refused) == 1 and "reduce-overhead" in refused[0] and "torch >= 2.12" in refused[0]
    else:
        assert calc._cuda_graph is not None and len(precedence) == 1
        assert not refused


@pytest.fixture
def fresh_triton_probe():
    triton_support._unsupported_reason.cache_clear()
    yield
    triton_support._unsupported_reason.cache_clear()


@pytest.mark.parametrize(("capability", "supported"), [((7, 5), False), ((8, 0), True), ((8, 9), True)])
def test_triton_kernels_require_compute_capability_8(monkeypatch, fresh_triton_probe, capability, supported):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=None: capability)
    monkeypatch.setattr(triton_support.importlib.util, "find_spec", lambda name: object())
    reason = triton_support.triton_unsupported_reason("cuda:0")
    assert (reason is None) is supported
    if not supported:
        assert "compute capability 7.5" in reason


def test_triton_kernels_refused_on_rocm(monkeypatch, fresh_triton_probe):
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    assert "ROCm" in triton_support.triton_unsupported_reason("cuda:0")


def test_low_capability_warns_for_inference_kernels(monkeypatch, stub_model, fresh_triton_probe):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=None: (7, 0))
    with pytest.warns(UserWarning, match=r"Triton inference kernels are not used \(compute capability 7\.0"):
        AIMNet2Calculator(stub_model, device="cuda:0", inference_kernels=True)


def test_old_warp_warns_for_inference_kernels(monkeypatch, stub_model):
    monkeypatch.setattr(triton_support, "triton_unsupported_reason", lambda device: None)
    monkeypatch.setattr(graph_options, "installed_versions", lambda: {**GOOD_VERSIONS, "warp-lang": "1.15.2"})
    with pytest.warns(UserWarning, match=r"kernels on blocks of atoms are not used .* 1\.15\.2 is older than 1\.16"):
        calc = AIMNet2Calculator(stub_model, device="cuda", inference_kernels=True)
    assert not calc._has_atom_block_kernels()
    # Graphs also need a newer nvalchemi-toolkit-ops, which these kernels do not use.
    monkeypatch.setattr(
        graph_options, "installed_versions", lambda: {**GOOD_VERSIONS, "nvalchemi-toolkit-ops": "0.4.1"}
    )
    assert graph_options.atom_blocks_dependency_problem() is None


def test_force_tolerance_rejects_differences_above_fp32_noise():
    ref = {"energy": torch.zeros(1), "charges": torch.zeros(1, 4), "forces": torch.ones(1, 4, 3)}
    same = (torch.zeros(1), ref["forces"] + 1e-5, torch.zeros(1, 4))
    numbers = torch.ones(4, dtype=torch.long)
    cache_module.CUDAGraphCache._compare(*same, ref, forces=True, B=1, N=4, numbers=numbers)
    off = (torch.zeros(1), ref["forces"] + 5e-4, torch.zeros(1, 4))
    with pytest.raises(RuntimeError, match="forces"):
        cache_module.CUDAGraphCache._compare(*off, ref, forces=True, B=1, N=4, numbers=numbers)


def test_graph_admission_checks_each_structure_without_padding():
    numbers = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1]])
    ref = {"energy": torch.zeros(2), "charges": torch.zeros(2, 4), "forces": torch.zeros(2, 4, 3)}
    ref["forces"][1, 0, 0] = 100
    # The third row is a graph capacity filler, never a third reference structure.
    e, f, q = torch.zeros(3), torch.zeros(3, 4, 3), torch.zeros(3, 4)
    e[1:] = torch.tensor([1e-5, 1.0])
    f[1] = ref["forces"][1]
    compare = cache_module.CUDAGraphCache._compare
    compare(e, f, q, ref, True, 2, 4, numbers)
    e[0] = 1e-5
    with pytest.raises(RuntimeError, match="energy"):
        compare(e, f, q, ref, True, 2, 4, numbers)
    e[0] = 0
    f[0, 0, 0] = 5e-4
    with pytest.raises(RuntimeError, match="forces"):
        compare(e, f, q, ref, True, 2, 4, numbers)


class _Driver:
    """The three functions of the CUDA driver that ``_create_stream`` calls; ``absent`` names one it does not export."""

    def __init__(self, error=0, absent=None):
        self.error, self.absent, self.depth, self.flags = error, absent, 0, []

    def __getattribute__(self, name):
        if name == object.__getattribute__(self, "absent"):
            raise AttributeError(f"libcuda.so.1: undefined symbol: {name}")
        return object.__getattribute__(self, name)

    def cuCtxPushCurrent_v2(self, context):
        self.depth += 1
        return 0

    def cuCtxPopCurrent_v2(self, context):
        self.depth -= 1
        return 0

    def cuStreamCreate(self, stream, flags):
        self.flags.append(flags)
        if self.error == 0:
            stream._obj.value = 0x1234
        return self.error


@pytest.mark.parametrize(
    ("driver", "error", "message"),
    [
        (None, OSError, "aimnet-no-such-driver"),
        (_Driver(absent="cuCtxPushCurrent_v2"), AttributeError, "cuCtxPushCurrent_v2"),
        (_Driver(absent="cuStreamCreate"), AttributeError, "cuStreamCreate"),
        (_Driver(error=2), RuntimeError, r"no CUDA stream could be created .*CUDA driver error 2"),
    ],
    ids=["no-library", "no-context-symbol", "no-stream-symbol", "create-fails"],
)
def test_capture_stream_failure_is_reported_and_leaves_nothing_behind(monkeypatch, driver, error, message):
    """Each driver failure raises an error that names it (the cache turns that into a fallback), restores the CUDA
    context and keeps no stream, so a later attempt works. The GPU suite checks the fallback itself."""
    load, working = ctypes.CDLL, _Driver()
    retired = collections.defaultdict(collections.deque)
    monkeypatch.setattr(_capture, "_RETIRED_STREAMS", retired)
    context = types.SimpleNamespace(context=1)
    monkeypatch.setitem(sys.modules, "warp", types.SimpleNamespace(device_from_torch=lambda device: context))
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda pointer, device: (pointer, device))
    device = torch.device("cuda", 0)

    # A missing library is a real loader error; the other drivers load.
    monkeypatch.setattr(ctypes, "CDLL", lambda name: load("aimnet-no-such-driver") if driver is None else driver)
    with pytest.raises(error, match=message):
        _capture.acquire_stream(device)
    assert not any(retired.values())
    assert driver is None or driver.depth == 0

    monkeypatch.setattr(ctypes, "CDLL", lambda name: working)
    assert _capture.acquire_stream(device) == (0x1234, 0)
    assert working.depth == 0 and working.flags == [1]  # non-blocking: a capture on torch 2.12 needs it
