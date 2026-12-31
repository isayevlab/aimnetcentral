"""Calculator calls on blocks of atoms (``inference_kernels=True``) against the default calculator."""

import copy
import math
import types

import pytest
import torch

from aimnet.calculators import AIMNet2Calculator
from aimnet.calculators.neighbor_buffers import ReusableAtomBlocks

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")


def _molecules(count, n=20):
    """``count`` different water clusters of ``n // 3`` molecules, with one more hydroxide or not, as a dense batch."""
    generator = torch.Generator().manual_seed(7)
    water = torch.tensor([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.9273, 0.0]])
    m = math.ceil(n / 3)
    side = math.ceil(m ** (1 / 3))
    cells = 3.1 * torch.cartesian_prod(*[torch.arange(float(side))] * 3)[:m]
    coord = (cells[:, None] + water).flatten(0, 1)[:n] + 0.08 * torch.randn((count, n, 3), generator=generator)
    numbers = torch.tensor([8, 1, 1]).repeat(m)[:n].expand(count, n).clone()
    return {"coord": coord.cuda(), "numbers": numbers.cuda(), "charge": torch.arange(count).float().cuda() % 2 - 1}


def _inputs():
    batch, large = _molecules(4), _molecules(1, 150)
    padded = {key: value.clone() for key, value in batch.items()}
    padded["numbers"][0, 0] = padded["numbers"][1, 5:] = 0
    padded["numbers"][3] = 0  # a structure of padding atoms only
    padded["coord"][padded["numbers"] == 0] = float("nan")
    sizes = torch.tensor([20, 1, 5], device="cuda")
    return {
        "single": {key: value[0] for key, value in batch.items()},
        "one dense": {key: value[:1] for key, value in batch.items()},
        "batch": batch,
        "padded": padded,
        "large": {key: value[0] for key, value in large.items()},
        "large batch": {key: torch.cat((value, value)) for key, value in large.items()},
        "mol_idx": {
            "coord": torch.cat((batch["coord"][0], batch["coord"][1, :1], batch["coord"][2, :5])),
            "numbers": torch.cat((batch["numbers"][0], batch["numbers"][1, :1], batch["numbers"][2, :5])),
            "charge": batch["charge"][:3],
            "mol_idx": torch.arange(3, device="cuda").repeat_interleave(sizes),
        },
    }


def _same(actual, expected, data):
    """Check each structure separately: neither padding nor a neighbor in the batch should increase its tolerance."""
    assert actual.keys() == expected.keys()
    for key in expected:
        assert actual[key].shape == expected[key].shape
        assert actual[key].dtype == expected[key].dtype
    if "charges" in expected:
        torch.testing.assert_close(actual["charges"], expected["charges"], atol=5e-6, rtol=0)

    z = data["numbers"]
    batch = expected["energy"].numel()
    if "mol_idx" in data:
        groups = data["mol_idx"]
    else:
        groups = torch.arange(batch, device=z.device).view(-1, 1).expand_as(z.reshape(batch, -1)).reshape(-1)
    for i in range(batch):
        rows = groups == i
        atoms = z.reshape(-1)[rows].count_nonzero().item()
        torch.testing.assert_close(
            actual["energy"].reshape(-1)[i], expected["energy"].reshape(-1)[i], atol=1e-6 * atoms + 2e-5, rtol=0
        )
        if "forces" in expected:
            ref = expected["forces"].reshape(-1, 3)[rows]
            atol = 5e-5 + 1e-5 * ref.abs().max().item() if ref.numel() else 5e-5
            torch.testing.assert_close(actual["forces"].reshape(-1, 3)[rows], ref, atol=atol, rtol=0)


@pytest.mark.parametrize("packed", [False, True])
def test_batch_tolerances_are_per_structure(packed):
    # The first structure has one real atom, the second has 60 and a much larger force.
    z = torch.ones((2, 60), dtype=torch.long)
    z[0, 1:] = 0
    data = {"numbers": z}
    if packed:
        data = {"numbers": z[z != 0], "mol_idx": torch.arange(2).repeat_interleave(torch.tensor([1, 60]))}
    ref = {"energy": torch.zeros(2), "forces": torch.zeros((*data["numbers"].shape, 3))}
    ref["forces"].reshape(-1, 3)[-1, 0] = 100
    _same({**ref, "energy": torch.tensor([2e-5, 7e-5])}, ref, data)
    with pytest.raises(AssertionError):
        _same({**ref, "energy": torch.tensor([3e-5, 0.0])}, ref, data)
    forces = ref["forces"].clone()
    forces.reshape(-1, 3)[0, 0] = 1e-4
    with pytest.raises(AssertionError):
        _same({**ref, "forces": forces}, ref, data)


def _engine(calc):
    (entry,) = calc._cuda_graph._engines.values()
    return getattr(entry.runner, "graph", entry.runner).engine


@pytest.fixture(scope="module", params=["aimnet2-2025", "aimnet2", "aimnet2-pd"])
def calculators(request):
    return AIMNet2Calculator(request.param, inference_kernels=True), AIMNet2Calculator(request.param)


@pytest.fixture
def graph_calculator(request):
    model = getattr(request, "param", "aimnet2-2025")
    yield (calc := AIMNet2Calculator(model, inference_kernels=True, cuda_graph=True))
    calc.clear_cuda_graphs()


ALTERED = {
    "hook": lambda calc: calc.model.aev.register_forward_hook(lambda *args: None),
    "trainable": lambda calc: calc.model.mlps[0][0].weight.requires_grad_(True),
    "float64": lambda calc: calc.model.double(),
    "activation": lambda calc: setattr(calc.model.mlps[0][1], "approximate", "tanh"),
    "bias in float64": lambda calc: setattr(calc.model.mlps[0][0].bias, "data", calc.model.mlps[0][0].bias.double()),
    "D3 table": lambda calc: calc.external_dftd3.c6ab[8, 1, 0].zero_(),
    "D3 table in float64": lambda calc: setattr(calc.external_dftd3, "cn_ref", calc.external_dftd3.cn_ref.double()),
    "D3 on another device": lambda calc: calc.external_dftd3.to("meta"),
    "Coulomb on another device": lambda calc: calc.model.outputs["srcoulomb"].to("meta"),
    "deterministic": lambda calc: setattr(calc, "_deterministic", True),
    "default kernels": lambda calc: setattr(calc, "inference_kernels", False),
    "CPU": lambda calc: setattr(calc, "device", "cpu"),
}


@pytest.mark.weights
@pytest.mark.parametrize("model", ["aimnet2-2025", "aimnet2", "aimnet2-pd", "aimnet2-nse", "aimnet2-rxn", *ALTERED])
def test_which_models_take_blocks(monkeypatch, model):
    """The decision reads only the model and needs no GPU."""
    monkeypatch.setattr("aimnet.kernels.WARP_CUDA_AVAILABLE", True)
    calc = AIMNet2Calculator("aimnet2-2025" if model in ALTERED else model, device="cpu", inference_kernels=True)
    calc.device = "cuda"
    if model in ALTERED:
        assert calc._supports_atom_blocks()
        ALTERED[model](calc)
    assert calc._supports_atom_blocks() == (model in ("aimnet2-2025", "aimnet2", "aimnet2-pd"))


@pytest.mark.gpu
@pytest.mark.weights
@cuda
@pytest.mark.parametrize("name", ["single", "one dense", "batch", "padded", "large", "large batch", "mol_idx"])
def test_regular_calls_match_the_default_calculator(calculators, name):
    kernels, reference = calculators
    data = _inputs()[name]
    kernels._atom_block_buffers = (None, None)
    results = [kernels(data, forces=True) for _ in range(2)]
    assert kernels._atom_block_buffers[1] is not None
    _same(results[0], reference(data, forces=True), data)
    for key, value in results[0].items():
        assert torch.equal(value, results[1][key])  # no atomic additions
    _same(kernels(data), reference(data), data)


@pytest.mark.gpu
@pytest.mark.weights
@cuda
@pytest.mark.parametrize("forces", [True, False])
@pytest.mark.parametrize("name", ["single", "one dense", "batch", "padded", "large", "large batch"])
@pytest.mark.parametrize(
    ("graph_calculator", "model"),
    [("aimnet2-2025", "aimnet2-2025"), ("aimnet2", "aimnet2")],
    indirect=["graph_calculator"],
)
def test_replays_match_the_default_calculator(graph_calculator, model, name, forces):
    data, reference = _inputs()[name], AIMNet2Calculator(model)
    wave = torch.sin(torch.arange(data["coord"].numel(), device="cuda")).view_as(data["coord"])
    for step in range(4):
        moved = {**data, "coord": data["coord"] + 0.02 * step * wave}  # every atom differently
        _same(graph_calculator(moved, forces=forces), reference(moved, forces=forces), moved)
    assert _engine(graph_calculator).blocks is not None
    assert graph_calculator._cuda_graph.captures == 1


@pytest.mark.gpu
@pytest.mark.weights
@cuda
@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("model", ["aimnet2-2025", "aimnet2", "aimnet2-pd"])
def test_every_element_of_a_model(model, cuda_graph):
    kernels, reference = (
        AIMNet2Calculator(model, inference_kernels=flag, cuda_graph=flag and cuda_graph) for flag in (True, False)
    )
    numbers = torch.tensor(reference.implemented_species).repeat(3)
    side = math.ceil(len(numbers) ** (1 / 3))
    cells = torch.cartesian_prod(*[torch.arange(float(side))] * 3)[: len(numbers)]
    coord = 3.36 * cells + 1.9 * torch.rand((len(numbers), 3), generator=torch.Generator().manual_seed(0))
    data = {"coord": coord.cuda(), "numbers": numbers.cuda(), "charge": torch.zeros((), device="cuda")}
    results = [kernels(data, forces=True) for _ in range(3 if cuda_graph else 1)]
    _same(results[-1], reference(data, forces=True), data)
    if cuda_graph:
        assert _engine(kernels).blocks is not None
        kernels.clear_cuda_graphs()
    else:
        assert kernels._atom_block_buffers[1] is not None


@pytest.mark.gpu
@pytest.mark.weights
@cuda
def test_rotations_need_no_new_graph(graph_calculator):
    """The longest list depends on the orientation, because the atoms are ordered along a curve in space."""
    data = _inputs()["large"]
    energy = graph_calculator(data, forces=True)["energy"]
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        rotation = torch.linalg.qr(torch.randn((3, 3), generator=generator))[0].cuda()
        turned = graph_calculator({**data, "coord": data["coord"] @ rotation}, forces=True)
        torch.testing.assert_close(turned["energy"], energy, atol=1e-4, rtol=0)
    assert graph_calculator._cuda_graph.captures == 1


@pytest.mark.gpu
@pytest.mark.weights
@cuda
@pytest.mark.parametrize("bad", [0, -1])
@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("name", ["batch", "large batch"])
def test_a_nan_stays_in_its_structure(name, cuda_graph, bad):
    """Unused places of a list refer to row 0: its charge must not reach other structures."""
    calc = AIMNet2Calculator("aimnet2-2025", inference_kernels=True, cuda_graph=cuda_graph)
    data = _inputs()[name]
    expected = [calc(data, forces=True) for _ in range(3)][-1]
    charge, coord = data["charge"].clone(), data["coord"].clone()
    charge[bad] = float("nan")
    coord[bad, 1] = coord[bad, 0]  # two atoms in one place
    others = torch.arange(len(charge)) != bad % len(charge)
    for change in ({"charge": charge}, {"coord": coord}):
        out = calc({**data, **change}, forces=True)
        assert out["energy"][bad].isnan()
        for key, value in expected.items():
            assert torch.equal(out[key][others], value[others])
    calc.clear_cuda_graphs()


@pytest.mark.gpu
@pytest.mark.weights
@cuda
def test_lists_grow_with_the_density(graph_calculator):
    data = _inputs()["large batch"]
    regular, reference = AIMNet2Calculator("aimnet2-2025", inference_kernels=True), AIMNet2Calculator("aimnet2-2025")
    wide = {**data, "coord": 1.6 * data["coord"]}
    for _ in range(3):
        graph_calculator(wide, forces=True)
    (entry,) = graph_calculator._cuda_graph._engines.values()
    before = entry.runner.capacity
    spoiled = data["coord"].clone()
    spoiled[0, 7, 1] = float("nan")
    with pytest.raises(ValueError, match="Coordinates must be finite"):  # no graph is recorded with them
        graph_calculator({**data, "coord": spoiled}, forces=True)
    _same(graph_calculator(wide, forces=True), reference(wide, forces=True), wide)
    assert entry.runner.rebuilds == 0
    for calc in (graph_calculator, regular, graph_calculator):
        _same(calc(data, forces=True), reference(data, forces=True), data)
    assert entry.runner.rebuilds == 1
    assert before < _engine(graph_calculator).blocks.counts.max() <= entry.runner.capacity
    layout, buffers = regular._atom_block_buffers
    tight = ReusableAtomBlocks(regular.cutoff, layout[0], layout[1], 16, torch.device("cuda"))
    regular._atom_block_buffers = (layout, tight)
    _same(regular(data, forces=True), reference(data, forces=True), data)
    assert regular._atom_block_buffers[1].capacity >= buffers.counts.max() > 16


@pytest.mark.gpu
@pytest.mark.weights
@cuda
@pytest.mark.parametrize("name", ["batch", "large"])
def test_graphs_recorded_under_autocast_use_no_blocks(monkeypatch, graph_calculator, name):
    """The kernels read float32 rows, and autocast makes matrix products in half precision."""
    built, create = [], ReusableAtomBlocks.__init__
    monkeypatch.setattr(ReusableAtomBlocks, "__init__", lambda self, *args: built.append(args) or create(self, *args))
    data, reference = _inputs()[name], AIMNet2Calculator("aimnet2-2025")
    with torch.autocast("cuda", torch.float16):
        for _ in range(3):
            actual, expected = (calc(data, forces=True) for calc in (graph_calculator, reference))
    assert graph_calculator._cuda_graph.captures == 1
    assert not built
    torch.testing.assert_close(actual["forces"], expected["forces"], atol=0.1, rtol=0)
    # Reusing the FP16 graph here would silently change the precision of the FP32 calculation.
    for _ in range(3):
        _same(graph_calculator(data, forces=True), reference(data, forces=True), data)
    assert built
    assert graph_calculator._cuda_graph.captures == 2
    with torch.autocast("cuda", torch.float16):
        replay = graph_calculator(data, forces=True)
    assert graph_calculator._cuda_graph.captures == 2
    torch.testing.assert_close(replay["forces"], expected["forces"], atol=0.1, rtol=0)


@pytest.mark.gpu
@pytest.mark.weights
@cuda
def test_another_stream_gets_its_own_lists(calculators):
    """Kernels of a call on the first stream may still read them."""
    kernels, reference = calculators
    data = _inputs()["large"]
    kernels(data, forces=True)
    first = kernels._atom_block_buffers[1]
    with torch.cuda.stream(torch.cuda.Stream()):
        _same(kernels(data, forces=True), reference(data, forces=True), data)
        assert kernels._atom_block_buffers[1] is not first


@pytest.mark.gpu
@pytest.mark.weights
@cuda
@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize(
    "option", ["set_dftd3_cutoff", "no switching function", "no Coulomb", "no dispersion", "D3 only"]
)
def test_long_range_settings(option, cuda_graph):
    options = {"no Coulomb": {"needs_coulomb": False}, "no dispersion": {"needs_dispersion": False}}
    options["D3 only"] = options["no Coulomb"]
    kernels, reference = (
        AIMNet2Calculator(
            "aimnet2-2025", inference_kernels=flag, cuda_graph=flag and cuda_graph, **options.get(option, {})
        )
        for flag in (True, False)
    )
    for calc in (kernels, reference):
        if option == "set_dftd3_cutoff":
            calc.set_dftd3_cutoff(6.0, 0.5)
        elif option == "no switching function":
            calc.set_dftd3_cutoff(6.0, 0.0)
        elif option == "D3 only":
            calc.set_lr_cutoff(7.0)
    for name in ("single", "batch", "large"):
        data = _inputs()[name]
        kernels._atom_block_buffers = (None, None)
        results = [kernels(data, forces=True) for _ in range(3 if cuda_graph else 1)]
        _same(results[-1], reference(data, forces=True), data)
        assert kernels._atom_block_buffers[1] is not None
        if cuda_graph:
            assert _engine(kernels).blocks is not None
            kernels.clear_cuda_graphs()


@pytest.mark.gpu
@pytest.mark.weights
@cuda
@pytest.mark.parametrize(
    "case",
    [
        "Coulomb cutoff",
        "hook",
        "autocast",
        "cell",
        "D3 table",
        "D3 on the CPU",
        "trainable",
        "empty system",
        "stress",
        "extra output",
    ],
)
def test_other_requests_keep_the_neighbor_matrix(case):
    kernels, reference = (AIMNet2Calculator("aimnet2-2025", inference_kernels=flag) for flag in (True, False))
    data, options, calls = _inputs()["single"], {"forces": True}, []
    if case == "Coulomb cutoff":
        for calc in (kernels, reference):
            calc.set_lr_cutoff(6.0)
    elif case == "hook":
        kernels.model.aev.register_forward_hook(lambda module, args, output: calls.append("d_ij" in output))
    elif case in ("cell", "stress"):
        data = {**data, "cell": 12.0 * torch.eye(3, device="cuda")}
        options["stress"] = case == "stress"
    elif case == "D3 table":
        for calc in (kernels, reference):
            calc.external_dftd3.c6ab[8, 1, 0, 0] = calc.external_dftd3.c6ab[1, 8, 0, 0] = 0.0
    elif case == "D3 on the CPU":  # only the constructor of the calculator moves this module
        kernels.external_dftd3 = copy.deepcopy(kernels.external_dftd3).cpu()
    elif case == "trainable":
        kernels.model.mlps[0][0].weight.requires_grad_(True)
    elif case == "extra output":
        for calc in (kernels, reference):
            calc.keys_out = [*calc.keys_out, "charges_pre"]
    elif case == "empty system":
        data = {**data, "mol_idx": (torch.arange(20, device="cuda") > 9).long() * 2, "charge": torch.zeros(3).cuda()}
    with torch.autocast("cuda", torch.float16, enabled=case == "autocast"):
        actual, expected = kernels(data, **options), reference(data, **options)
    assert kernels._atom_block_buffers == (None, None)
    assert calls == ([True] if case == "hook" else [])
    assert actual.keys() == expected.keys()
    assert ("charges_pre" in actual) == (case == "extra output")
    torch.testing.assert_close(actual["energy"], expected["energy"], atol=1e-4, rtol=0)
    torch.testing.assert_close(actual["forces"], expected["forces"], atol=2e-3 if case == "autocast" else 5e-5, rtol=0)


@pytest.mark.gpu
@pytest.mark.weights
@cuda
def test_changed_weights_are_used():
    kernels, reference = (AIMNet2Calculator("aimnet2-2025", inference_kernels=flag) for flag in (True, False))
    data = _inputs()["single"]
    before = kernels(data, forces=True)["energy"]
    with torch.no_grad():
        for calc in (kernels, reference):
            calc.model.conv_a.agh.mul_(1.01)
            calc.model.aev.shifts_s.add_(0.01)
            calc.external_dftd3.c6ab.mul_(1.1)
    after = kernels(data, forces=True)
    assert abs(after["energy"] - before) > 1e-2
    _same(after, reference(data, forces=True), data)


@pytest.mark.gpu
@pytest.mark.weights
@cuda
@pytest.mark.parametrize("name", ["batch", "large"])
def test_another_default_device(name):
    data = _inputs()[name]
    expected = AIMNet2Calculator("aimnet2-2025")(data, forces=True)
    with torch.device("cuda"):
        calc = AIMNet2Calculator("aimnet2-2025", inference_kernels=True)
        _same(calc(data, forces=True), expected, data)
    assert calc._atom_block_buffers[1] is not None


@pytest.mark.gpu
@pytest.mark.weights
@cuda
def test_copies():
    kernels, reference = (AIMNet2Calculator("aimnet2-2025", inference_kernels=flag) for flag in (True, False))
    data = _inputs()["single"]
    kernels(data)
    clone, altered = copy.deepcopy(kernels), copy.deepcopy(reference)
    for calc in (copy.copy(kernels), clone):  # either may run in another thread than the original
        _same(calc(data, forces=True), reference(data, forces=True), data)
        assert calc._atom_block_buffers[1] not in (None, kernels._atom_block_buffers[1])
    for calc in (clone, altered):
        calc.model.outputs["srcoulomb"].envelope = "cosine"
    assert not clone._supports_atom_blocks() and kernels._supports_atom_blocks()
    _same(clone(data, forces=True), altered(data, forces=True), data)


def _charged_input(self, data, *, hessian=False):
    return AIMNet2Calculator.prepare_input(self, {**data, "charge": data["charge"] + 1}, hessian=hessian)


def _separate_halves(self, data, **options):
    data = AIMNet2Calculator.make_nbmat(self, data, **options)
    first = torch.arange(len(data["nbmat"]), device="cuda")[:, None] < 10
    data["nbmat"] = data["nbmat"].masked_fill(first != (data["nbmat"] < 10), len(data["coord"]))
    return data


def _with_distances(self, data):
    return {"longest": data["d_ij"].max(), **AIMNet2Calculator.process_output(self, data)}


@pytest.mark.gpu
@pytest.mark.weights
@cuda
@pytest.mark.parametrize(
    ("name", "method", "changes_energy"),
    [
        ("prepare_input", _charged_input, True),
        ("make_nbmat", _separate_halves, True),
        ("process_output", _with_distances, False),
    ],
)
def test_replaced_steps_of_an_evaluation_are_respected(name, method, changes_energy):
    """Such a step may read or write what blocks of atoms do not have."""
    data = _inputs()["single"]
    changed = type("Changed", (AIMNet2Calculator,), {name: method})
    kernels, reference = (changed("aimnet2-2025", inference_kernels=flag) for flag in (True, False))
    expected = reference(data, forces=True)
    _same(kernels(data, forces=True), expected, data)
    assert kernels._atom_block_buffers == (None, None)

    calc = AIMNet2Calculator("aimnet2-2025", inference_kernels=True)
    assert (abs(calc(data)["energy"] - expected["energy"]).item() > 0.01) == changes_energy
    assert calc._atom_block_buffers[1] is not None
    setattr(calc, name, types.MethodType(method, calc))  # on the instance
    _same(calc(data, forces=True), expected, data)


@pytest.mark.gpu
@pytest.mark.weights
@cuda
def test_prepare_input_still_returns_neighbor_matrices(calculators):
    """The public method serves callers who run the model themselves, on the canonical path."""
    kernels, reference = calculators
    prepared, expected = (calc.prepare_input(_inputs()["single"]) for calc in (kernels, reference))
    assert "_atom_blocks" not in prepared
    assert prepared["nbmat"].shape == expected["nbmat"].shape
    torch.testing.assert_close(
        kernels.model(prepared)["energy"], reference.model(expected)["energy"], atol=1e-5, rtol=0
    )


@pytest.mark.parametrize("last_linear", [True, False])
def test_atom_blocks_require_scalar_energy_head(monkeypatch, last_linear):
    """Replacing a scalar head with a multi-output head must invalidate block eligibility."""
    from aimnet.calculators._graph_options import atom_blocks_dependency_problem, cuda_graph_platform_problem
    from aimnet.models.aimnet2 import AIMNet2
    from aimnet.modules.core import AtomicSum, Output

    if problem := cuda_graph_platform_problem() or atom_blocks_dependency_problem():
        pytest.skip(problem)
    monkeypatch.setattr("aimnet.kernels.WARP_CUDA_AVAILABLE", True)
    model = AIMNet2(
        aev={"rc_s": 5.0, "nshifts_s": 16},
        nfeature=16,
        d2features=True,
        ncomb_v=12,
        hidden=([8], [8], [8]),
        aim_size=8,
        outputs={
            "energy_mlp": Output({"last_linear": last_linear}, 8, 1, "aim", "energy"),
            "atomic_sum": AtomicSum("energy", "energy"),
        },
    )
    model.eval().requires_grad_(False)
    calc = AIMNet2Calculator(model, device="cpu", inference_kernels=True)
    calc.device = "cuda"  # Only inspect the model, without a CUDA allocation.
    assert calc._supports_atom_blocks()
    calc.model.outputs.energy_mlp.mlp[0] = torch.nn.Linear(8, 2).eval().requires_grad_(False)
    assert not calc._supports_atom_blocks()
