"""Regression tests for CUDA graph ownership, invalidation and public API contracts.

These compare against the unchanged regular calculator, not another copy of the
graph engine. In particular, correctness must survive returning to an *old*
layout after callers mutate their tensors, and changes invisible at the original
capture geometry must not be silently omitted at subsequent geometries.
"""

import gc
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from aimnet.calculators import AIMNet2Calculator
from aimnet.calculators.cuda_graph import _capture as capture_module

pytestmark = [pytest.mark.gpu, pytest.mark.weights]

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)


def _water(batch=1):
    coord = torch.tensor([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.927297, 0.0]], device="cuda")
    numbers = torch.tensor([8, 1, 1], device="cuda")
    if batch > 1:
        coord = coord.unsqueeze(0).repeat(batch, 1, 1)
        numbers = numbers.unsqueeze(0).repeat(batch, 1)
    return {"coord": coord, "numbers": numbers, "charge": torch.zeros((), device="cuda")}


def _copy(data):
    return {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in data.items()}


def _assert_same(result, reference):
    assert result.keys() == reference.keys()
    for key in reference:
        assert result[key].shape == reference[key].shape, key
        assert result[key].dtype == reference[key].dtype, key
        assert result[key].device == reference[key].device, key
        atol, rtol = {"energy": (1e-4, 0.0), "charges": (1e-5, 0.0)}.get(key, (2e-4, 2e-5))
        torch.testing.assert_close(result[key], reference[key], atol=atol, rtol=rtol)


def _capture(calc, data, forces=True):
    for _ in range(3):
        result = calc(data, forces=forces)
    assert calc._cuda_graph is not None
    assert len(calc._cuda_graph._engines) > 0, "the test must exercise a genuinely captured graph"
    return result


@pytest.fixture
def pair_factory():
    pairs = []

    def make(sparse=False):
        threshold = 0 if sparse else 120
        graph = AIMNet2Calculator("aimnet2-2025", cuda_graph=True, nb_threshold=threshold)
        regular = AIMNet2Calculator("aimnet2-2025", cuda_graph=False, nb_threshold=threshold)
        pairs.append((graph, regular))
        return graph, regular

    yield make
    for graph, _ in pairs:
        if graph._cuda_graph is not None:
            graph._cuda_graph.clear()
    pairs.clear()
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("batch,scalar", [(1, True), (3, True), (3, False)])
def test_mutable_charge_return_to_original_layout(pair_factory, sparse, batch, scalar):
    """A -> mutate caller Q to B -> fresh A must not replay B's Q through A's key."""
    graph, regular = pair_factory(sparse)
    data = _water(batch)
    if not scalar:
        data["charge"] = torch.zeros(batch, device="cuda")
    original = _copy(data)
    _capture(graph, data)
    data["charge"].add_(1.0)
    _assert_same(_capture(graph, data), regular(data, forces=True))
    result = graph(original, forces=True)
    _assert_same(result, regular(original, forces=True))
    torch.testing.assert_close(
        result["charges"].reshape(batch, -1).sum(-1), torch.zeros(batch, device="cuda"), atol=1e-5, rtol=0.0
    )


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_mutable_species_return_to_original_layout(pair_factory, sparse):
    graph, regular = pair_factory(sparse)
    data = _water()
    original = _copy(data)
    _capture(graph, data)
    data["numbers"][[0, 1]] = data["numbers"][[1, 0]].clone()
    _assert_same(_capture(graph, data), regular(data, forces=True))
    _assert_same(graph(original, forces=True), regular(original, forces=True))


@pytest.mark.parametrize("budget_reduced", [False, True], ids=["normal-budget", "zero-budget"])
def test_sparse_rebuild_keeps_owned_charge(pair_factory, budget_reduced):
    """A capacity rebuild must use the layout's snapshot, not a mutated caller Q."""
    graph, regular = pair_factory(sparse=True)
    water = _water()
    lattice = torch.cartesian_prod(*(torch.arange(3, device="cuda") for _ in range(3))).float()

    def cluster(spacing):
        return {
            "coord": (water["coord"][None] + spacing * lattice[:, None]).reshape(-1, 3),
            "numbers": water["numbers"].repeat(len(lattice)),
            "charge": torch.zeros((), device="cuda"),
        }

    initial = cluster(4.2)
    original = _copy(initial)
    _capture(graph, initial)
    entry = next(iter(graph._cuda_graph._engines.values()))
    initial["charge"].add_(1.0)
    _capture(graph, initial)
    compressed = {**original, "coord": cluster(2.7)["coord"]}
    if budget_reduced:
        graph._cuda_graph.cache_memory_fraction = 0.0
        with pytest.warns(RuntimeWarning, match="rebuilt sparse engine exceeds the cache memory budget"):
            result = graph(compressed, forces=True)
        _assert_same(result, regular(compressed, forces=True))
        assert all(cached is not entry for cached in graph._cuda_graph._engines.values())
    else:
        _assert_same(graph(compressed, forces=True), regular(compressed, forces=True))
        assert entry.rebuilds == entry.runner.rebuilds
    assert entry.runner.rebuilds >= 1, "geometry must actually exercise the overflow/rebuild path"
    _assert_same(graph(original, forces=True), regular(original, forces=True))


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_inference_tensors_for_layout_only(pair_factory, sparse):
    """Inference numbers/Q have no version counter; normal coordinates remain differentiable internally."""
    graph, regular = pair_factory(sparse)
    data = _water()
    with torch.inference_mode():
        data["numbers"] = data["numbers"].clone()
        data["charge"] = data["charge"].clone()
    for _ in range(3):
        _assert_same(graph(data, forces=True), regular(data, forces=True))
    with torch.inference_mode():
        data["charge"].add_(1.0)
    for _ in range(3):
        _assert_same(graph(data, forces=True), regular(data, forces=True))


def test_bfloat16_charge_input_matches_regular_cast(pair_factory):
    graph, regular = pair_factory()
    data = _water()
    data["charge"] = data["charge"].to(torch.bfloat16)
    for _ in range(3):
        _assert_same(graph(data, forces=True), regular(data, forces=True))


@pytest.mark.parametrize("already_captured", [False, True])
def test_charge_autograd_contract_survives_repeated_calls(pair_factory, already_captured):
    graph, regular = pair_factory()
    data = _water()
    if already_captured:
        _capture(graph, data, forces=False)
    data["charge"].requires_grad_(True)
    for _ in range(3):
        result, reference = graph(data), regular(data)
        _assert_same(result, reference)
        assert result["energy"].requires_grad
        actual = torch.autograd.grad(result["energy"].sum(), data["charge"])[0]
        expected = torch.autograd.grad(reference["energy"].sum(), data["charge"])[0]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_model_parameter_autograd_after_capture_uses_regular_path(pair_factory):
    graph, regular = pair_factory()
    data = _water()
    _capture(graph, data, forces=False)
    graph_weight = graph.model.outputs.energy_mlp.mlp[4].weight
    reference_weight = regular.model.outputs.energy_mlp.mlp[4].weight
    graph_weight.requires_grad_(True)
    reference_weight.requires_grad_(True)
    for _ in range(3):
        result, reference = graph(data), regular(data)
        _assert_same(result, reference)
        assert result["energy"].requires_grad
        actual = torch.autograd.grad(result["energy"].sum(), graph_weight)[0]
        expected = torch.autograd.grad(reference["energy"].sum(), reference_weight)[0]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("kind", ["d3_s8", "aev_eta", "parameter_replace", "parameter_inplace", "load_state_assign"])
def test_settings_and_weights_changed_after_capture(pair_factory, sparse, kind):
    graph, regular = pair_factory(sparse)
    # A pair gives D3 a meaningful intermolecular contribution without a large test system.
    data = _water()
    data["coord"] = torch.cat((data["coord"], data["coord"] + data["coord"].new_tensor([3.0, 0.4, 0.0])))
    data["numbers"] = data["numbers"].repeat(2)
    _capture(graph, data)
    for calc in (graph, regular):
        with torch.no_grad():
            layer = calc.model.mlps[0][0]
            if kind == "d3_s8":
                calc.external_dftd3.s8 *= 1.5
            elif kind == "aev_eta":
                calc.model.aev.eta_s *= 1.1
            elif kind == "parameter_replace":
                layer.weight = torch.nn.Parameter(
                    layer.weight.detach().clone() * 1.01, requires_grad=layer.weight.requires_grad
                )
            elif kind == "parameter_inplace":
                layer.weight.mul_(1.01)
            else:
                state = {key: value.detach().clone() for key, value in calc.model.state_dict().items()}
                state["mlps.0.0.weight"].mul_(1.01)
                calc.model.load_state_dict(state, assign=True)
    for _ in range(3):
        _assert_same(graph(data, forces=True), regular(data, forces=True))
    assert len(graph._cuda_graph._engines) > 0, "a supported updated model must recapture, not stay on regular forever"


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_replaced_parameter_storage_outlives_a_discarded_replay(pair_factory, sparse):
    """A replay is launched before the contract check: it may only read storage the cache entry keeps alive."""
    graph, regular = pair_factory(sparse)
    data = _water()
    _capture(graph, data)
    (entry,) = graph._cuda_graph._engines.values()
    old_ptr = graph.model.mlps[0][0].weight.data_ptr()
    assert any(t.data_ptr() == old_ptr for t in entry.keepalive)
    for calc in (graph, regular):
        layer = calc.model.mlps[0][0]
        with torch.no_grad():
            layer.weight = torch.nn.Parameter(
                layer.weight.detach().clone() * 1.01, requires_grad=layer.weight.requires_grad
            )
    gc.collect()
    torch.cuda.empty_cache()
    for _ in range(3):
        _assert_same(graph(data, forces=True), regular(data, forces=True))
    torch.cuda.synchronize()


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("forces", [False, True], ids=["energy-only", "energy-forces"])
def test_resize_roundtrip_is_checked_before_old_graph_launch(pair_factory, monkeypatch, sparse, forces):
    """A detached keepalive does not pin the address when its shared storage is resized.

    The final parameter shape/content are identical and valid. Ordinary resize_,
    not .data/raw-pointer mutation, reallocates the shared StorageImpl. Never replay
    the old graph, even speculatively. The spy prevents an unfixed test run from
    poisoning its CUDA context with a known dangling-pointer graph launch.
    """
    graph, regular = pair_factory(sparse)
    data = _water()
    layer = graph.model.mlps[0][0]
    original = layer.weight.detach().clone()
    shape = original.shape
    backing = torch.empty(8 * 1024 * 1024, device="cuda", dtype=torch.float32)  # dedicated 32 MiB allocation
    layer.weight = torch.nn.Parameter(backing[: original.numel()].view(shape), requires_grad=False)
    layer.weight.copy_(original)
    del backing
    _capture(graph, data, forces=forces)
    (entry,) = graph._cuda_graph._engines.values()
    old_ptr = layer.weight.data_ptr()
    assert any(t.data_ptr() == old_ptr for t in entry.keepalive)
    layer.weight.resize_(16 * 1024 * 1024)  # force 64 MiB storage; detached views share the reallocated storage
    layer.weight.resize_(shape)
    layer.weight.copy_(original)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    assert layer.weight.data_ptr() != old_ptr
    assert torch.equal(layer.weight, original)

    attempted_launches = []

    def forbidden_launch(*args, **kwargs):
        attempted_launches.append(True)
        raise AssertionError("captured storage moved: an old graph launch would access freed memory")

    monkeypatch.setattr(entry.runner, "launch", forbidden_launch)
    _assert_same(graph(data, forces=forces), regular(data, forces=forces))
    assert not attempted_launches, "storage safety must be checked before, not after, replay"
    for _ in range(3):
        _assert_same(graph(data, forces=forces), regular(data, forces=forces))
    assert graph._cuda_graph._engines, "the restored valid model must recapture and retain acceleration"
    assert all(cached is not entry for cached in graph._cuda_graph._engines.values())


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("forces", [False, True], ids=["energy-only", "energy-forces"])
def test_external_d3_buffer_replacement_retains_old_storage(pair_factory, sparse, forces):
    graph, regular = pair_factory(sparse)
    data = _water()
    data["coord"] = torch.cat((data["coord"], data["coord"] + data["coord"].new_tensor([3.0, 0.4, 0.0])))
    data["numbers"] = data["numbers"].repeat(2)
    _capture(graph, data, forces=forces)
    (entry,) = graph._cuda_graph._engines.values()
    old_ptr = graph.external_dftd3.c6ab.data_ptr()
    assert any(t.data_ptr() == old_ptr for t in entry.keepalive)
    for calc in (graph, regular):
        calc.external_dftd3.c6ab = calc.external_dftd3.c6ab.detach().clone() * 1.01
    gc.collect()
    torch.cuda.empty_cache()
    for _ in range(3):
        _assert_same(graph(data, forces=forces), regular(data, forces=forces))
    assert graph._cuda_graph._engines, "a supported buffer replacement must recapture"
    assert all(cached is not entry for cached in graph._cuda_graph._engines.values())


def test_model_invalidation_discards_sparse_overflow_before_result(pair_factory, monkeypatch):
    """A stale speculative graph may overflow, but must not rebuild under the changed model."""
    graph, regular = pair_factory(sparse=True)
    water = _water()
    lattice = torch.cartesian_prod(*(torch.arange(3, device="cuda") for _ in range(3))).float()
    data = {
        "coord": (water["coord"][None] + 4.2 * lattice[:, None]).reshape(-1, 3),
        "numbers": water["numbers"].repeat(len(lattice)),
        "charge": torch.zeros((), device="cuda"),
    }
    _capture(graph, data)
    (entry,) = graph._cuda_graph._engines.values()
    for calc in (graph, regular):
        calc.external_dftd3.s8 *= 1.1
    compressed = {**data, "coord": (water["coord"][None] + 2.7 * lattice[:, None]).reshape(-1, 3)}
    attempted_results = []

    def forbidden_result():
        attempted_results.append(True)
        raise AssertionError("invalidated speculative result must not be read or trigger a rebuild")

    monkeypatch.setattr(entry.runner, "result", forbidden_result)
    _assert_same(graph(compressed, forces=True), regular(compressed, forces=True))
    assert not attempted_results
    assert entry.runner.rebuilds == 0
    assert bool(entry.runner.graph.overflow), "the chosen geometry must actually overflow the old graph"
    for _ in range(3):
        _assert_same(graph(compressed, forces=True), regular(compressed, forces=True))
    assert graph._cuda_graph._engines
    assert all(cached is not entry for cached in graph._cuda_graph._engines.values())


def _bond_length(data):
    coord = data["coord"]
    if coord.ndim == 3:
        return (coord[:, 0] - coord[:, 1]).norm(dim=-1).mean()
    return (coord[0] - coord[1]).norm()


def _moved(data):
    result = _copy(data)
    result["coord"][1, 0] += 0.4
    return result


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("target", ["model", "aev"])
def test_hooks_invisible_at_capture_geometry_are_not_omitted(pair_factory, sparse, when, target):
    graph, regular = pair_factory(sparse)
    data = _water()
    r0 = float(_bond_length(data))
    if when == "after":
        _capture(graph, data)

    def extra_energy(module, inputs, output):
        return {**output, "energy": output["energy"] + (_bond_length(output) - r0).pow(4).double()}

    def changed_aev(module, inputs, output):
        return {**output, "g_sv": output["g_sv"] * (1.0 + (_bond_length(output) - r0).pow(4))}

    handles = []
    for calc in (graph, regular):
        module = calc.model if target == "model" else calc.model.aev
        handles.append(module.register_forward_hook(extra_energy if target == "model" else changed_aev))
    try:
        for _ in range(3):
            _assert_same(graph(data, forces=True), regular(data, forces=True))
        moved = _moved(data)
        for _ in range(3):
            _assert_same(graph(moved, forces=True), regular(moved, forces=True))
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("kind", ["instance_forward", "subclass"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_custom_forward_uses_regular_path(pair_factory, kind, when):
    graph, regular = pair_factory()
    data = _water()
    r0 = float(_bond_length(data))
    if when == "after":
        _capture(graph, data)
    base = type(graph.model)

    class ExtraEnergyModel(base):
        def forward(self, inputs):
            output = super().forward(inputs)
            return {**output, "energy": output["energy"] + (_bond_length(output) - r0).pow(4).double()}

    def new_forward(self, inputs):
        output = base.forward(self, inputs)
        return {**output, "energy": output["energy"] + (_bond_length(output) - r0).pow(4).double()}

    for calc in (graph, regular):
        if kind == "subclass":
            calc.model.__class__ = ExtraEnergyModel
        else:
            calc.model.forward = types.MethodType(new_forward, calc.model)
    for _ in range(3):
        _assert_same(graph(data, forces=True), regular(data, forces=True))
    moved = _moved(data)
    for _ in range(3):
        _assert_same(graph(moved, forces=True), regular(moved, forces=True))


_WARP_REBUILD_CHILD = """
import gc
import json
import sys
import warnings

import torch

import aimnet
from aimnet.calculators import AIMNet2Calculator

METHANE = [[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]]
WATER = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
HYDROXIDE = [[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]
FORMALDEHYDE = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.0, 0.94, -0.59], [0.0, -0.94, -0.59]]
methane, water = (METHANE, [6, 1, 1, 1, 1], 0.0), (WATER, [8, 1, 1], 0.0)
hydroxide, formaldehyde = (HYDROXIDE, [8, 1], -1.0), (FORMALDEHYDE, [6, 8, 1, 1], 0.0)


def padded(systems, atoms):
    filler = [[1.5 + 0.1 * i, 1.0, 0.5] for i in range(atoms)]
    return {
        "coord": torch.tensor([xyz + filler[: atoms - len(z)] for xyz, z, _ in systems], device="cuda"),
        "numbers": torch.tensor([z + [0] * (atoms - len(z)) for _, z, _ in systems], device="cuda"),
        "charge": torch.tensor([q for _, _, q in systems], device="cuda"),
    }


def periodic(systems):
    return {
        "coord": torch.tensor([atom for xyz, _, _ in systems for atom in xyz], device="cuda"),
        "numbers": torch.tensor([atom for _, z, _ in systems for atom in z], device="cuda"),
        "charge": torch.tensor([q for _, _, q in systems], device="cuda"),
        "mol_idx": torch.tensor([i for i, (_, z, _) in enumerate(systems) for _ in z], device="cuda"),
        "cell": 9.0 * torch.eye(3, device="cuda").repeat(len(systems), 1, 1),
    }


if sys.argv[1] == "sparse":  # more atoms than nb_threshold
    threshold, batch, later = 4, padded([methane] * 3, 5), periodic([water])
else:
    threshold = 6
    batch = padded([water, hydroxide, formaldehyde], 5)
    later = periodic([water, hydroxide, methane, formaldehyde])

replays = 0
replay = torch.cuda.CUDAGraph.replay


def counted(self):
    global replays
    replays += 1
    return replay(self)


torch.cuda.CUDAGraph.replay = counted
graphed = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=threshold, cuda_graph=True)
regular = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=threshold)
reference = regular(dict(batch), forces=True)


def evaluate():
    before = replays
    result = graphed(dict(batch), forces=True)
    return {
        "replays": replays - before,
        "errors": {key: float((result[key] - reference[key]).abs().max()) for key in ("energy", "charges", "forces")},
    }


def replaced_kernel_code():
    # Of the Warp kernel code that the graph retains, how much its module no longer lists as loaded: [replaced, all].
    runner = next(iter(graphed._cuda_graph._engines.values())).runner
    graph = getattr(getattr(runner, "graph", runner), "warp_graph", None)
    if graph is None:
        return None
    modules = [m for m in gc.get_objects() if type(m).__name__ == "Module" and type(m).__module__.startswith("warp")]
    loaded = {id(code) for module in modules for code in module.execs.values()}
    return [sum(id(code) not in loaded for code in graph.module_execs), len(graph.module_execs)]


with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    for _ in range(3):
        before = evaluate()
    replaced_before = replaced_kernel_code()
    regular(later, forces=True)  # another calculator, periodic input: rebuilds the neighbor-list module
    replaced_after = replaced_kernel_code()
    after = [evaluate() for _ in range(2)]
print(
    json.dumps({
        "aimnet": aimnet.__file__,
        "before": before,
        "after": after,
        "replaced_before": replaced_before,
        "replaced_after": replaced_after,
        "captures": graphed._cuda_graph.captures,
        "engines": len(graphed._cuda_graph._engines),
        "graph_warnings": [str(w.message) for w in record if "CUDA-graph" in str(w.message)],
    })
)
"""


def _start_child(script, *args):
    """Run ``script`` in a fresh interpreter on this checkout, to its end or its crash."""
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(  # noqa: S603 -- fixed test source, current Python interpreter, no shell
        [sys.executable, "-c", script, *args],
        env=env,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def _run_child(script, *args):
    """The JSON report that ``script`` prints last."""
    child = _start_child(script, *args)
    assert child.returncode == 0, child.stderr[-3000:]
    report = json.loads(child.stdout.splitlines()[-1])
    assert Path(report["aimnet"]).is_relative_to(Path(__file__).resolve().parents[1])
    return report


@pytest.mark.slow  # a fresh interpreter: the rebuild happens once per process, so an earlier test would hide it
@pytest.mark.parametrize("engine", ["sparse", "dense"])
def test_replay_is_unaffected_by_a_warp_module_rebuild(engine):
    """A periodic evaluation after the capture makes Warp rebuild, and unload, a module whose kernels the graph runs."""
    report = _run_child(_WARP_REBUILD_CHILD, engine)
    limits = {"energy": 1e-4, "charges": 1e-5, "forces": 2e-4}  # as _assert_same
    for result in (report["before"], *report["after"]):
        assert result["replays"] == 1, report
        assert all(result["errors"][key] <= limits[key] for key in limits), report
    assert (report["captures"], report["engines"]) == (1, 1), report
    assert not report["graph_warnings"]
    # The test means nothing unless the periodic call replaced code that the graph still runs. If a dependency starts
    # to register these kernels earlier, find another call that rebuilds the module instead of dropping this check.
    assert report["replaced_before"][0] == 0, report
    assert report["replaced_after"][0] > 0, report


_NO_WARP_KERNEL_CHILD = """
import json
import warnings

import torch

import aimnet
from aimnet.calculators import AIMNet2Calculator

warnings.simplefilter("error", RuntimeWarning)
calc = AIMNet2Calculator("aimnet2", device="cuda", cuda_graph=True)
calc.external_dftd3 = None  # the dense engine's only Warp kernels
water = {
    "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], device="cuda").expand(2, 3, 3),
    "numbers": torch.tensor([[8, 1, 1]] * 2, device="cuda"),
    "charge": torch.zeros(2, device="cuda"),
}
for _ in range(2):
    calc(dict(water), forces=True)
print(json.dumps({"aimnet": aimnet.__file__, "engines": len(calc._cuda_graph._engines)}))
"""


@pytest.mark.slow  # a fresh interpreter: Warp must not have used the device yet
def test_capture_without_warp_kernels_in_a_fresh_process():
    """Warp allocates when it first uses a device, which a running capture forbids: that must happen before it."""
    assert _run_child(_NO_WARP_KERNEL_CHILD)["engines"] == 1


_SURVIVOR_CHILD = """
import gc
import json
import sys
import warnings

import torch

import aimnet
from aimnet.calculators import AIMNet2Calculator
from aimnet.calculators.cuda_graph import cache as cache_module
from aimnet.calculators.cuda_graph import dense, sparse

warnings.simplefilter("ignore")
print(json.dumps({"aimnet": aimnet.__file__}), flush=True)
engine, *scenarios = sys.argv[1:]
WATER = torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
WORKSPACE = 4096 * 1024 * 2 + 16 * 1024 * 8  # bytes of a default cuBLAS workspace
calls = {"replay": 0, "capture": 0}
replay, capture_begin = torch.cuda.CUDAGraph.replay, torch.cuda.CUDAGraph.capture_begin


def counted_replay(self):
    calls["replay"] += 1
    return replay(self)


def counted_capture_begin(self, *args, **kwargs):
    calls["capture"] += 1
    return capture_begin(self, *args, **kwargs)


torch.cuda.CUDAGraph.replay, torch.cuda.CUDAGraph.capture_begin = counted_replay, counted_capture_begin
empty_cache = torch.cuda.empty_cache
others = []  # what the rest of the process allocates whenever memory was given back to the device
occupy = False


def allocate_canaries():
    others.extend(torch.full((WORKSPACE,), 7, dtype=torch.uint8, device="cuda") for _ in range(4))


def empty_cache_and_occupy():
    # Without other allocations, the memory of a dropped graph often comes back to the same address, which hides that
    # another graph still uses it.
    empty_cache()
    if occupy:
        allocate_canaries()


torch.cuda.empty_cache = empty_cache_and_occupy


def layout(index, spacing=3.1):
    # Waters on a grid: 300 or more atoms use the sparse engine, 90 or more the dense one.
    molecules = (100 if engine == "sparse" else 30) + index
    grid = spacing * torch.cartesian_prod(*[torch.arange(5.0)] * 3)[:molecules]
    return {
        "coord": (grid[:, None] + WATER).reshape(-1, 3).cuda(),
        "numbers": torch.tensor([8, 1, 1] * molecules, device="cuda"),
        "charge": torch.zeros(1, device="cuda"),
    }


def calculator(cuda_graph=True):
    return AIMNet2Calculator("aimnet2", device="cuda", cuda_graph=cuda_graph)


regular, first, second = calculator(cuda_graph=False), calculator(), calculator()


def graphed(calc, *layouts):
    global occupy
    calc.clear_cuda_graphs()
    calc._cuda_graph.cache_size = 16
    for data in layouts:
        for _ in range(3):
            calc(dict(data), forces=True)
    assert len(calc._cuda_graph._engines) == len(layouts)
    occupy = True
    return calc


def replays(calc, *layouts):
    global occupy
    # Largest errors of three alternating replays of each layout, which must not write to other allocations. Unused
    # memory is given back to the device around each of them, so that memory a graph no longer owns is not left mapped.
    references = [regular(dict(data), forces=True) for data in layouts]
    errors = {"energy": 0.0, "forces": 0.0}
    torch.cuda.empty_cache()
    before = dict(calls)
    for data, reference in list(zip(layouts, references)) * 3:
        result = calc(dict(data), forces=True)
        torch.cuda.synchronize()
        for key in errors:
            errors[key] = max(errors[key], float((result[key] - reference[key]).abs().max()))
        torch.cuda.empty_cache()
    counts = {"replay": (calls["replay"] - before["replay"]) / len(layouts), "capture": calls["capture"] - before["capture"]}
    intact = all(bool((other == 7).all()) for other in others)
    occupy = False
    others.clear()
    return {"errors": errors, "counts": counts, "intact": intact}


def clear_one_calculator():
    graphed(first, layout(0)), graphed(second, layout(0))
    first.clear_cuda_graphs()
    return replays(second, layout(0))


def evict_from_the_cache():
    calc = graphed(first, layout(0), layout(1))
    calc._cuda_graph.cache_size = 2
    for _ in range(3):
        calc(layout(2), forces=True)
    assert len(calc._cuda_graph._engines) == 2
    return replays(calc, layout(1), layout(2))  # the new graph may have taken over blocks of the one that stayed


def rebuild_on_overflow():
    calc = graphed(first, layout(0), layout(1))
    calc(layout(0, spacing=2.6), forces=True)
    assert [entry.runner.rebuilds for entry in calc._cuda_graph._engines.values()] == [0, 1]
    return replays(calc, layout(1), layout(0, spacing=2.6))


def delete_one_calculator():
    deleted, kept = graphed(calculator(), layout(0)), graphed(first, layout(1))
    del deleted
    gc.collect()
    before = replays(kept, layout(1))
    # The next calculator may take over what the deleted one left, and is dropped in turn.
    graphed(second, layout(0)).clear_cuda_graphs()
    after = replays(kept, layout(1))
    return {
        "errors": {key: max(before["errors"][key], after["errors"][key]) for key in before["errors"]},
        "counts": after["counts"],
        "intact": before["intact"] and after["intact"],
    }


def reject_a_capture():
    calc = graphed(first, layout(0))
    compare = cache_module.CUDAGraphCache._compare

    def disagree(*args):
        raise RuntimeError("injected disagreement")

    cache_module.CUDAGraphCache._compare = staticmethod(disagree)
    try:
        for _ in range(2):
            calc(layout(1), forces=True)
    finally:
        cache_module.CUDAGraphCache._compare = staticmethod(compare)
    assert len(calc._cuda_graph._engines) == 1 and calls["capture"] >= 2
    return replays(calc, layout(0))


def fail_inside_a_capture():
    calc = graphed(first, layout(0))
    model = sparse.StaticSparseAIMNet2 if engine == "sparse" else dense.StaticDenseAIMNet2
    forward = model.forward

    def failing(self, coord):
        result = forward(self, coord)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("injected capture failure")
        return result

    model.forward = failing
    try:
        for _ in range(2):
            calc(layout(1), forces=True)
    finally:
        model.forward = forward
    gc.collect()
    assert len(calc._cuda_graph._engines) == 1
    calc(layout(2), forces=True), calc(layout(2), forces=True)  # the pool still takes captures
    assert len(calc._cuda_graph._engines) == 2
    return replays(calc, layout(0), layout(2))


def clear_all_workspaces():
    calc = graphed(first, layout(0))
    torch._C._cuda_clearCublasWorkspaces()  # as torch.compile does around each of its own recordings
    allocate_canaries()
    return replays(calc, layout(0))  # which first gives unused memory back to the device


for scenario in scenarios:
    print(json.dumps({"scenario": scenario, **globals()[scenario]()}), flush=True)
"""

_SURVIVOR_SCENARIOS = {
    "sparse": (
        "clear_one_calculator",
        "evict_from_the_cache",
        "rebuild_on_overflow",
        "delete_one_calculator",
        "reject_a_capture",
        "fail_inside_a_capture",
        "clear_all_workspaces",
    ),
    "dense": (
        "clear_one_calculator",
        "evict_from_the_cache",
        "delete_one_calculator",
        "reject_a_capture",
        "fail_inside_a_capture",
        "clear_all_workspaces",
    ),
}
# Torch 2.10 and 2.11 do not protect graphs from this one (see "Limits of this protection" in docs/cuda_graph.md).
_UNPROTECTED = {"clear_all_workspaces"} if capture_module._workspaces_outlive_graphs(torch.__version__) else set()
_survivor_reports: dict[str, tuple[dict, str]] = {}


@pytest.mark.slow  # one fresh interpreter per engine: a failure is a CUDA error that no later test would survive
@pytest.mark.parametrize(
    ("engine", "scenario"), [(engine, name) for engine, names in _SURVIVOR_SCENARIOS.items() for name in names]
)
def test_dropping_a_graph_leaves_the_others_replayable(engine, scenario):
    """However a graph is dropped, or all cuBLAS workspaces of the process are cleared, the graphs that stay replay
    correctly and touch no memory that is not theirs."""
    if scenario in _UNPROTECTED:
        pytest.skip("this PyTorch keeps the workspaces in the regular pool")
    if engine not in _survivor_reports:
        names = [name for name in _SURVIVOR_SCENARIOS[engine] if name not in _UNPROTECTED]
        child = _start_child(_SURVIVOR_CHILD, engine, *names)
        lines = [json.loads(line) for line in child.stdout.splitlines() if line.startswith("{")]
        assert Path(lines[0]["aimnet"]).is_relative_to(Path(__file__).resolve().parents[1])
        _survivor_reports[engine] = {line["scenario"]: line for line in lines[1:]}, child.stderr[-3000:]
    reports, stderr = _survivor_reports[engine]
    assert scenario in reports, f"the child process ended after {list(reports)}: {stderr}"
    report = reports[scenario]
    assert report["counts"] == {"replay": 3, "capture": 0}, report
    assert report["errors"]["energy"] <= 1e-3, report
    assert report["errors"]["forces"] <= 2e-4, report
    assert report["intact"], report
