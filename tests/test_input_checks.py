"""Inputs that ``AIMNet2Calculator`` must refuse because the model would return plausible, wrong numbers for them."""

import functools
import warnings

import numpy as np
import pytest
import torch

from aimnet.calculators import AIMNet2Calculator
from aimnet.calculators.cuda_graph._nonfinite import mark_outputs, nonfinite_mark

METHANE = [[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]]
SPECIES = [6, 1, 1, 1, 1]
SUFFIXES = ("", "_lr", "_coulomb", "_dftd3")


@functools.cache
def _shared_calc(device, cuda_graph):
    return AIMNet2Calculator("aimnet2", device=device, cuda_graph=cuda_graph)


@pytest.fixture(scope="module")
def calc():
    return AIMNet2Calculator("aimnet2", device="cpu")


@pytest.fixture(scope="module", params=[False, True], ids=["regular", "cuda_graph"])
def cuda_calc(request):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return _shared_calc("cuda", request.param)


def _methane(device="cpu", scale=1.0):
    return {
        "coord": torch.tensor(METHANE, device=device) * scale,
        "numbers": torch.tensor(SPECIES, device=device),
        "charge": torch.zeros(1, device=device),
    }


def _periodic(data):
    return {**data, "cell": torch.eye(3, device=data["coord"].device) * 12.0}


def _run(calc, data, request):
    """Evaluate ``data`` for one kind of request; "hvp" is ``hessian_vector_product``."""
    if request == "hvp":
        return calc.hessian_vector_product(data, torch.ones(len(METHANE), 3, device=data["coord"].device))
    if request == "stress":
        data = _periodic(data)
        if "nbmat" in data:
            data.update({f"shifts{suffix}": torch.zeros(*data["nbmat"].shape, 3) for suffix in SUFFIXES})
    return calc(data, **({} if request == "energy" else {request: True}))


def _count_syncs(function):
    """Run ``function`` and count the PyTorch operations in it that make the host wait for the GPU."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            function()
        finally:
            torch.cuda.set_sync_debug_mode("default")
    return sum("called a synchronizing" in str(w.message) for w in caught)


REQUESTS = ["energy", "forces", "stress", "hessian", "hvp"]


# --- caller-supplied flat neighbor lists (#176) ---------------------------------------------------------------------


def _neighbors(systems, rows, device="cpu"):
    """Flat lists of ``rows`` rows: the rows of each system list one another, unused slots point at the final row."""
    nbmat = torch.full((rows, 6), rows - 1)
    for system in systems:
        for i in system:
            others = [j for j in system if j != i]
            nbmat[i, : len(others)] = torch.tensor(others)
    nbmat = nbmat.to(device)
    return {f"nbmat{suffix}": nbmat for suffix in SUFFIXES}


def _with_rows(data, position, n=1):
    """Insert ``n`` zero-number rows before row ``position``."""
    coord, numbers = data["coord"], data["numbers"]
    return {
        **data,
        "coord": torch.cat([coord[:position], coord.new_full((n, 3), 0.4), coord[position:]]),
        "numbers": torch.cat([numbers[:position], numbers.new_zeros(n), numbers[position:]]),
    }


def _bad_lists(case, device="cpu"):
    data = _methane(device)
    if case == "pad listed":
        return {**_with_rows(data, 5), **_neighbors([range(6)], 7, device)}
    if case == "pad not listed":
        return {**_with_rows(data, 5), **_neighbors([range(5)], 7, device)}
    if case == "interior pad and final dummy":
        return {**_with_rows(_with_rows(data, 5), 2), **_neighbors([[0, 1, 3, 4, 5]], 7, device)}
    if case == "two trailing pads":
        return {**_with_rows(data, 5, 2), **_neighbors([range(5)], 7, device)}
    assert case == "no dummy row"
    return {**data, **_neighbors([range(5)], 5, device)}


BAD_LISTS = ["pad listed", "pad not listed", "interior pad and final dummy", "two trailing pads", "no dummy row"]


@pytest.mark.parametrize("request_", REQUESTS)
@pytest.mark.parametrize("case", BAD_LISTS)
def test_flat_nbmat_rejects_misplaced_padding(calc, case, request_):
    with pytest.raises(ValueError, match="mode-1 neighbors must list every real atom before one final dummy row"):
        _run(calc, _bad_lists(case), request_)


@pytest.mark.parametrize("caller_dummy", [False, True])
@pytest.mark.parametrize("request_", REQUESTS)
@pytest.mark.filterwarnings("ignore:Switching to DSF Coulomb")
def test_flat_nbmat_accepts_both_dummy_layouts(calc, request_, caller_dummy):
    data = _methane()
    expected = _run(calc, data, request_)
    if caller_dummy:
        data = _with_rows(data, 5)
    actual = _run(calc, {**data, **_neighbors([range(5)], 6)}, request_)
    if request_ == "hvp":
        expected, actual = {"hvp": expected}, {"hvp": actual}
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=1e-4, rtol=1e-6)


def test_flat_nbmat_with_a_rectangular_batch(calc):
    """A (B, N, 3) batch that is flattened may carry flat lists over its B * N rows, without padding."""
    single = [_methane(), _methane(scale=1.03)]
    batch = {key: torch.stack([data[key] for data in single]) for key in ("coord", "numbers")}
    batch["charge"] = torch.zeros(2)
    lists = _neighbors([range(5), range(5, 10)], 11)
    out = calc({**batch, **lists})
    torch.testing.assert_close(out["energy"], torch.cat([calc(data)["energy"] for data in single]), atol=1e-4, rtol=0)
    batch["numbers"][0, 4] = 0
    with pytest.raises(ValueError, match="got 10 atoms \\(9 real\\) for 11 nbmat rows"):
        calc({**batch, **lists})


def test_batched_hessian_with_flat_nbmat_rebuilds_the_lists(calc):
    """A mol_idx Hessian request splits the systems and builds their lists itself, so padding may sit anywhere."""
    single = [_methane(), _methane(scale=1.03)]
    data = {
        "coord": torch.cat([single[0]["coord"], torch.zeros(1, 3), single[1]["coord"], torch.zeros(1, 3)]),
        "numbers": torch.tensor([*SPECIES, 0, *SPECIES, 0]),
        "mol_idx": torch.tensor([0] * 6 + [1] * 6),
        "charge": torch.zeros(2),
        **_neighbors([range(5), range(6, 11)], 12),
    }
    out = calc(data, hessian=True)
    for energy, reference in zip(out["energy"], single, strict=True):
        torch.testing.assert_close(energy, calc(reference)["energy"], atol=1e-4, rtol=0)
    with pytest.raises(ValueError, match="mode-1"):  # without a Hessian the caller's lists are used
        calc(data)


@pytest.mark.parametrize("edit", ["numpy", "data", "in place"])
def test_flat_nbmat_check_sees_every_edit_of_cpu_numbers(calc, edit):
    """Edits through a shared numpy array or ``.data`` leave the tensor's version unchanged."""
    array = np.array([*SPECIES, 0])
    numbers = torch.from_numpy(array)
    data = {**_with_rows(_methane(), 5), "numbers": numbers, **_neighbors([range(5)], 6)}
    calc(data)
    {"numpy": array, "data": numbers.data, "in place": numbers}[edit][4] = 0
    with pytest.raises(ValueError, match="got 6 atoms \\(4 real\\) for 6 nbmat rows"):
        calc(data)


@pytest.mark.gpu
def test_flat_nbmat_check_runs_once_per_cuda_tensor(monkeypatch):
    """The check reads the device, so an unchanged tensor is checked once; other rows or contents check again."""
    calc = _shared_calc("cuda", False)
    checked = []
    original = AIMNet2Calculator._check_mode1_rows

    def spy(numbers, rows):
        checked.append(rows)
        return original(numbers, rows)

    monkeypatch.setattr(AIMNet2Calculator, "_check_mode1_rows", staticmethod(spy))
    data = _with_rows(_methane("cuda"), 5)
    good = _neighbors([range(5)], 6, "cuda")
    calc({**data, **good})
    calc({**data, "coord": data["coord"] * 1.01, **good})
    assert checked == [6]
    with pytest.raises(ValueError, match="mode-1"):
        calc({**data, **_neighbors([range(5)], 7, "cuda")})
    calc({**data, **good})
    assert checked == [6, 7]
    data["numbers"][2] = 0
    with pytest.raises(ValueError, match="mode-1"):
        calc({**data, **good})


@pytest.mark.gpu
def test_flat_nbmat_checks_cuda(cuda_calc):
    """Caller lists never reach a graph, whose key would not know them, and the regular path refuses them."""
    data = _methane("cuda")
    for _ in range(3):
        expected = cuda_calc(data, forces=True)
    for case in BAD_LISTS:
        for request in ("energy", "forces", "forces", "forces", "hessian"):
            with pytest.raises(ValueError, match="mode-1"):
                _run(cuda_calc, _bad_lists(case, "cuda"), request)
    lists = _neighbors([range(5)], 6, "cuda")
    for good in (data, _with_rows(data, 5)):
        for _ in range(3):
            actual = cuda_calc({**good, **lists}, forces=True)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], atol=1e-4, rtol=1e-6)


# --- non-finite input (#177) ----------------------------------------------------------------------------------------

BAD_VALUES = [float("nan"), float("inf"), float("-inf")]
LAYOUTS = ["single", "large", "batch", "flat", "padded", "large batch"]


def _layout(name, device="cpu"):
    """A valid input and the index of one coordinate of a real atom in it."""
    if name in ("single", "large"):
        copies = 1 if name == "single" else 30  # 150 atoms, above the default nb_threshold
        coord = torch.cat([torch.tensor(METHANE) + torch.tensor([4.0 * i, 0.0, 0.0]) for i in range(copies)])
        data, bad = {"coord": coord, "numbers": torch.tensor(SPECIES * copies), "charge": torch.zeros(1)}, (2, 0)
    elif name == "large batch":
        single = _layout("large")[0]
        data = {key: torch.stack([single[key], single[key]]) for key in ("coord", "numbers")}
        data["charge"], bad = torch.zeros(2), (1, 7, 1)
    else:
        data = {
            "coord": torch.stack([torch.tensor(METHANE), 1.03 * torch.tensor(METHANE)]),
            "numbers": torch.tensor([SPECIES, SPECIES]),
            "charge": torch.zeros(2),
        }
        bad = (1, 3, 2)
        if name == "flat":
            data = {**data, "coord": data["coord"].flatten(0, 1), "numbers": data["numbers"].flatten()}
            data["mol_idx"], bad = torch.tensor([0] * 5 + [1] * 5), (8, 2)
        elif name == "padded":
            data["coord"] = torch.cat([torch.full((2, 1, 3), float("nan")), data["coord"]], dim=1)
            data["numbers"] = torch.cat([torch.zeros(2, 1, dtype=torch.long), data["numbers"]], dim=1)
            bad = (1, 4, 2)
    return {key: value.to(device) for key, value in data.items()}, bad


def _spoil(data, index, value=float("nan")):
    coord = data["coord"].clone()
    coord[index] = value
    return {**data, "coord": coord}


@pytest.mark.parametrize("value", BAD_VALUES)
@pytest.mark.parametrize("request_", REQUESTS)
def test_nonfinite_coordinates_raise(calc, request_, value):
    data, bad = _layout("single")
    with pytest.raises(ValueError, match=r"Coordinates must be finite; got NaN or infinity for atoms \[2\]"):
        _run(calc, _spoil(data, bad, value), request_)


@pytest.mark.parametrize("request_", ["forces", "hessian"])
@pytest.mark.parametrize("name", LAYOUTS)
def test_nonfinite_coordinates_raise_in_every_layout(calc, name, request_):
    data, bad = _layout(name)
    calc._validate_finite(data)
    with pytest.raises(ValueError, match="Coordinates must be finite") as error:
        calc(_spoil(data, bad), **{request_: True})
    assert str(list(bad[:-1]) if len(bad) == 3 else bad[0]) in str(error.value)  # the caller's own indices


def test_nonfinite_coordinates_raise_without_species_validation(calc):
    data = _spoil(*_layout("single"))
    with pytest.raises(ValueError, match="Coordinates must be finite"):
        calc(data, validate_species=False)
    with pytest.raises(ValueError, match="Coordinates must be finite"):
        calc.hessian_vector_product(data, torch.ones(5, 3), validate_species=False)


@pytest.mark.parametrize("convert", [torch.Tensor.tolist, torch.Tensor.numpy, torch.Tensor.double])
def test_nonfinite_check_reads_every_input_type(calc, convert):
    data = _spoil(*_layout("single"))
    with pytest.raises(ValueError, match="Coordinates must be finite"):
        calc({key: convert(value) for key, value in data.items()})


def test_finite_check_uses_the_model_precision(calc):
    """A value beyond float32 becomes infinite on conversion; a sum beyond float32 of valid values is no error."""
    data = _layout("single")[0]
    with pytest.raises(ValueError, match="Coordinates must be finite"):
        calc(_spoil({**data, "coord": data["coord"].double()}, (2, 0), 1e300))
    calc._validate_finite({**data, "coord": torch.full((5, 3), 3e38)})


@pytest.mark.filterwarnings("ignore:Switching to DSF Coulomb")
@pytest.mark.parametrize("value", [*BAD_VALUES, 3e38])
def test_nonfinite_padding_changes_nothing(calc, monkeypatch, value):
    """Such input, and valid values whose sum overflows, pass without the slower check that names the atoms."""
    data, _ = _layout("padded")
    finite = {**data, "coord": data["coord"].nan_to_num(0.3)}
    data = _spoil(data, data["numbers"] == 0, value)
    with monkeypatch.context() as patch:
        patch.setattr(AIMNet2Calculator, "_reject_nonfinite", lambda *args: pytest.fail("took the slow check"))
        actual = [calc(request, forces=True) for request in (data, _periodic(data))]
    for out, request in zip(actual, (finite, _periodic(finite)), strict=True):
        for key, expected in calc(request, forces=True).items():
            torch.testing.assert_close(out[key], expected, atol=1e-6, rtol=0)


@pytest.mark.gpu
def test_nonfinite_padding_is_checked_on_the_device():
    """Valid input costs one host read, and non-finite padding one more; nothing is copied to the host."""
    calc = _shared_calc("cuda", False)
    data, bad = _layout("padded", "cuda")
    finite = {**data, "coord": data["coord"].nan_to_num(0.3)}
    for wrap in (dict, _periodic):
        assert _count_syncs(lambda wrap=wrap: calc._validate_finite(wrap(finite))) == 1
        assert _count_syncs(lambda wrap=wrap: calc._validate_finite(wrap(data))) == 2
    for request in (finite, data):
        calc(request, forces=True)
    syncs = [_count_syncs(lambda request=request: calc(request, forces=True)) for request in (finite, data)]
    assert syncs[1] == syncs[0] + 1
    for where in ({"numbers": data["numbers"].cpu()}, {"coord": data["coord"].cpu()}):  # compared on the host
        calc._validate_finite({**data, **where})
        with pytest.raises(ValueError, match="Coordinates must be finite"):
            calc._validate_finite(_spoil({**data, **where}, bad))


@pytest.mark.parametrize("name", ["single", "batch", "flat"])
@pytest.mark.parametrize("value", BAD_VALUES)
def test_nonfinite_cell_raises(calc, name, value):
    data, _ = _layout(name)
    cells = [torch.eye(3) * 12.0]
    if name != "single":
        cells.append(cells[0].repeat(2, 1, 1))
    for cell in cells:
        cell.view(-1, 3, 3)[-1, 0, 0] = value
        with pytest.raises(ValueError, match="The cell must be finite"):
            calc({**data, "cell": cell}, forces=True)


@pytest.mark.filterwarnings("ignore:Switching to DSF Coulomb")
@pytest.mark.parametrize("flat", [False, True])
def test_system_made_only_of_padding_may_have_any_cell(calc, flat):
    data, _ = _layout("batch")
    data["numbers"][0] = 0
    data["cell"] = (torch.eye(3) * 12.0).repeat(2, 1, 1)
    data["cell"][0] = float("nan")
    if flat:
        data["mol_idx"] = torch.tensor([0] * 5 + [1] * 5)
        data.update(coord=data["coord"].flatten(0, 1), numbers=data["numbers"].flatten())
    reference = calc(_periodic(_methane(scale=1.03)))
    torch.testing.assert_close(calc(data)["energy"][1:], reference["energy"], atol=1e-5, rtol=0)


@pytest.mark.filterwarnings("ignore:Switching to DSF Coulomb")
@pytest.mark.parametrize("value", BAD_VALUES)
@pytest.mark.parametrize("name", ["single", "large", "batch", "flat"])
def test_nonfinite_charge_gives_nan(calc, name, value):
    """A bad charge already shows in the result, so it does not raise."""
    data, _ = _layout(name)
    data["charge"][-1] = value
    for request in (data, _periodic(data)):
        out = calc(request, forces=True)
        assert out["energy"][-1].isnan()
        assert out["energy"][:-1].isfinite().all()
        assert out["forces"].reshape(-1, 3)[-1].isnan().all()


def test_ase_raises_for_nonfinite_coordinates(calc):
    ase = pytest.importorskip("ase")
    from aimnet.calculators import AIMNet2ASE

    atoms = ase.Atoms(SPECIES, METHANE, calculator=AIMNet2ASE(calc))
    atoms.positions[2, 0] = float("nan")
    with pytest.raises(ValueError, match="Coordinates must be finite"):
        atoms.get_potential_energy()


@pytest.mark.gpu
@pytest.mark.parametrize("name", LAYOUTS)
@pytest.mark.parametrize("forces", [True, False])
def test_nonfinite_coordinates_raise_on_the_regular_path_cuda(name, forces):
    data, bad = _layout(name, "cuda")
    for cuda_graph in (False, True) if name == "flat" else (False,):  # mol_idx input never replays
        for value in BAD_VALUES:
            with pytest.raises(ValueError, match="Coordinates must be finite"):
                _shared_calc("cuda", cuda_graph)(_spoil(data, bad, value), forces=forces)


# --- non-finite coordinates in a replayed CUDA graph ----------------------------------------------------------------

REPLAYED = [name for name in LAYOUTS if name != "flat"]


def test_marking_keeps_finite_results_bitwise():
    generator = torch.Generator().manual_seed(0)
    coord, forces = (torch.randn(3, 4, 3, generator=generator) for _ in range(2))
    energy, charges = torch.randn(3, dtype=torch.float64, generator=generator), torch.randn(3, 4, generator=generator)
    coord[0, 0] = torch.tensor([3e38, 3e38, -0.0])  # a sum beyond float32
    for tensor in (energy, forces, charges):
        tensor.view(-1)[:2] = torch.tensor([-0.0, 0.0])
    for pads in (None, torch.tensor([[False, False, False, True]] * 3)):
        marked = mark_outputs(nonfinite_mark(coord, pads), energy, forces, charges)
        for actual, expected in zip(marked, (energy, forces, charges), strict=True):
            assert actual.dtype == expected.dtype
            assert torch.equal(actual, expected)
            assert torch.equal(actual.signbit(), expected.signbit())
    assert mark_outputs(nonfinite_mark(coord), energy, None, charges)[1] is None


@pytest.mark.parametrize("value", BAD_VALUES)
def test_marking_selects_one_structure_and_ignores_padding(value):
    coord = torch.ones(3, 4, 3)
    coord[0, 3] = value  # padding
    coord[1, 2, 1] = value
    mark = nonfinite_mark(coord, torch.tensor([[False, False, False, True]] * 3))
    for output in mark_outputs(mark, torch.ones(3), torch.ones(3, 4, 3), torch.ones(3, 4)):
        assert output[1].isnan().all()
        assert torch.equal(output[[0, 2]], torch.ones_like(output[[0, 2]]))


class _Replays:
    """A calculator with cleared graphs, whose replays, captures and fallback warnings can be counted."""

    def __init__(self, monkeypatch):
        self.calc = _shared_calc("cuda", True)
        self.graphs = self.calc._cuda_graph
        self.graphs.clear()
        self.graphs._warned = False
        self.launched, self._captured = 0, self.graphs.captures
        launch = type(self.graphs)._launch

        def counted(cache, key, *args):
            done = launch(cache, key, *args)
            self.launched += done
            return done

        monkeypatch.setattr(type(self.graphs), "_launch", counted)

    @property
    def captures(self):
        return self.graphs.captures - self._captured

    def replay(self, data, **request):
        """Evaluate ``data`` and assert that a captured graph answered."""
        before = (self.launched, self.graphs.captures, len(self.graphs._engines))
        out = self.calc(data, **request)
        assert (self.launched, self.graphs.captures, len(self.graphs._engines)) == (before[0] + 1, *before[1:])
        return out


@pytest.fixture
def replays(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return _Replays(monkeypatch)


def _assert_close(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        assert expected[key].isfinite().all()
        torch.testing.assert_close(actual[key], expected[key], atol=1e-3, rtol=1e-6)


def _assert_structure_is_nan(out, system, expected):
    """Every output of ``system`` is NaN; the other structures match the regular path."""
    n_systems = len(expected["energy"])
    for key, value in out.items():
        assert value.shape == expected[key].shape
        value, good = value.reshape(n_systems, -1), expected[key].reshape(n_systems, -1)
        others = [i for i in range(n_systems) if i != system]
        torch.testing.assert_close(value[others], good[others], atol=1e-3, rtol=1e-6)
        assert value[system].isnan().all()


@pytest.mark.gpu
@pytest.mark.filterwarnings("error:AIMNet2Calculator. CUDA-graph")
@pytest.mark.parametrize("name", REPLAYED)
@pytest.mark.parametrize("forces", [True, False])
def test_replay_gives_nan_for_the_affected_structure(replays, name, forces):
    data, bad = _layout(name, "cuda")
    reference = _shared_calc("cuda", False)(data, forces=forces)
    for _ in range(2):
        replays.calc(data, forces=forces)
    assert replays.captures == 1
    for system in range(len(reference["energy"])):
        for value in BAD_VALUES:
            index = (system, *bad[1:]) if len(bad) == 3 else bad
            out = replays.replay(_spoil(data, index, value), forces=forces)
            _assert_structure_is_nan(out, system, reference)
            _assert_close(replays.replay(data, forces=forces), reference)


@pytest.mark.gpu
@pytest.mark.filterwarnings("error:AIMNet2Calculator. CUDA-graph")
@pytest.mark.parametrize("kernels", [None, "neighbor matrix", "atom blocks"])
@pytest.mark.parametrize(("name", "host_reads"), [("single", 0), ("padded", 0), ("large batch", 1)])
def test_replay_host_reads_and_input_types(replays, monkeypatch, name, host_reads, kernels):
    """A replay adds no host read, whatever its coordinates, and marks every kind of input that it accepts."""
    # One calculator for both settings, which are part of a graph's key: clearing the graphs of one of two graph
    # calculators breaks the other one (#184).
    monkeypatch.setattr(replays.calc, "inference_kernels", kernels is not None)
    monkeypatch.setattr(replays.calc, "_inference_aev_cache", None)
    if kernels == "neighbor matrix":
        monkeypatch.setattr(replays.calc, "_supports_atom_blocks", lambda: False)
    data, bad = _layout(name, "cuda")
    reference = _shared_calc("cuda", False)(data, forces=True)
    for _ in range(2):
        replays.calc(data, forces=True)
    assert replays.captures == 1
    assert (replays.calc._inference_aev_cache is not None) == (kernels is not None)

    broken = _spoil(data, bad)
    for request in (data, broken):
        replays.replay(request, forces=True)
        assert _count_syncs(lambda request=request: replays.replay(request, forces=True)) == host_reads

    system = bad[0] if len(bad) == 3 else 0
    same_structure = (*bad[:-2], bad[-2] - 1, 0)
    double = {**data, "coord": data["coord"].double()}
    cases = {
        "cpu": ({key: value.cpu() for key, value in broken.items()}, {}),
        "numpy": ({key: value.cpu().numpy() for key, value in broken.items()}, {}),
        "float64": (_spoil(double, bad), {}),
        "beyond float32": (_spoil(double, bad, 1e300), {}),
        "no species check": (broken, {"validate_species": False}),
        "inf and -inf": (_spoil(_spoil(data, bad, float("inf")), same_structure, float("-inf")), {}),
    }
    for request, options in cases.values():
        _assert_structure_is_nan(replays.replay(request, forces=True, **options), system, reference)
        _assert_close(replays.replay(data, forces=True), reference)


@pytest.mark.gpu
@pytest.mark.parametrize("name", REPLAYED)
@pytest.mark.parametrize("forces", [True, False])
def test_no_graph_is_captured_with_nonfinite_coordinates(replays, name, forces):
    """The first sighting and the call that would capture raise, and the next valid calls capture and replay."""
    data, bad = _layout(name, "cuda")
    broken = _spoil(data, bad)
    for _ in range(4):
        with pytest.raises(ValueError, match="Coordinates must be finite"):
            replays.calc(broken, forces=forces)
    assert replays.captures == 0
    for _ in range(2):
        replays.calc(data, forces=forces)
    assert replays.captures == 1
    _assert_close(replays.replay(data, forces=forces), _shared_calc("cuda", False)(data, forces=forces))
    assert not replays.graphs._warned


@pytest.mark.gpu
def test_filler_rows_and_first_reuse_with_nonfinite_coordinates(replays):
    """A graph for four rows serves three. Its first use for them is compared with the regular path, so it raises."""
    calc, regular = replays.calc, _shared_calc("cuda", False)
    coord = torch.stack([torch.tensor(METHANE) * (1 + 0.01 * i) for i in range(4)])
    data = {"coord": coord, "numbers": torch.tensor([SPECIES] * 4), "charge": torch.zeros(4)}
    data["numbers"][:, 4] = 0
    data = {key: value.cuda() for key, value in data.items()}
    data["coord"][0, 4] = float("inf")  # padding of the molecule that is copied into the filler row
    for _ in range(2):
        calc(data, forces=True)
    three = {key: value[:3] for key, value in data.items()}
    with pytest.raises(ValueError, match="Coordinates must be finite"):
        calc(_spoil(three, (1, 0, 0)), forces=True)
    reference = regular(three, forces=True)
    _assert_close(replays.replay(three, forces=True), reference)
    for system in (1, 0):  # row 0 is also the filler
        out = replays.replay(_spoil(three, (system, 0, 0)), forces=True)
        _assert_structure_is_nan(out, system, reference)
    _assert_close(replays.replay(three, forces=True), reference)
    assert replays.captures == 1
    assert not replays.graphs._warned


@pytest.mark.gpu
def test_neighbor_capacity_is_not_rebuilt_with_nonfinite_coordinates(replays):
    """A structure with a non-finite atom adds no neighbors, however dense it is. If another structure overflows the
    capacity, a new graph would be recorded, so that call raises and leaves the graph as it was."""
    calc, regular = replays.calc, _shared_calc("cuda", False)
    data, bad = _layout("large batch", "cuda")
    reference = regular(data, forces=True)
    for _ in range(2):
        calc(data, forces=True)
    (entry,) = replays.graphs._engines.values()
    out = replays.replay(_spoil(data, (0,)), forces=True)  # every atom of the first structure
    _assert_structure_is_nan(out, 0, reference)

    # The same molecules in a compact block instead of a row: about three times the neighbors.
    row = 4.0 * torch.arange(30.0)
    block = 3.6 * torch.stack([torch.arange(30) % 5, torch.arange(30) // 5 % 3, torch.arange(30) // 15], dim=1)
    block[:, 0] -= row
    dense = data["coord"].clone()
    dense[1] += block.repeat_interleave(5, dim=0).cuda()
    dense = {**data, "coord": dense}
    _assert_structure_is_nan(replays.replay(_spoil(dense, bad), forces=True), 1, reference)
    for _ in range(2):
        with pytest.raises(ValueError, match=r"Coordinates must be finite; got NaN or infinity for atoms \[\[0, 7\]\]"):
            calc(_spoil(dense, (0, 7, 1)), forces=True)
        assert bool(entry.runner.graph.overflow)
    assert entry.runner.rebuilds == 0
    _assert_close(replays.replay(data, forces=True), reference)

    reference = regular(dense, forces=True)
    _assert_close(calc(dense, forces=True), reference)
    assert entry.runner.rebuilds == 1
    assert list(replays.graphs._engines.values()) == [entry]
    _assert_structure_is_nan(replays.replay(_spoil(dense, (0, 7, 1)), forces=True), 0, reference)
    assert not replays.graphs._warned


@pytest.mark.gpu
def test_nonfinite_coordinates_other_requests_cuda(cuda_calc):
    """Stress, Hessian and periodic requests never replay, so they raise with ``cuda_graph=True`` as well."""
    data, bad = _layout("single", "cuda")
    for request in ("stress", "hessian", "hvp"):
        with pytest.raises(ValueError, match="Coordinates must be finite"):
            _run(cuda_calc, _spoil(data, bad), request)
    for value in BAD_VALUES:
        cell = torch.eye(3, device="cuda") * 12.0
        cell[0, 0] = value
        for where in ("cuda", "cpu"):
            with pytest.raises(ValueError, match="The cell must be finite"):
                cuda_calc({**data, "cell": cell.to(where)}, forces=True)


@pytest.mark.gpu
@pytest.mark.parametrize("name", LAYOUTS)
def test_nonfinite_charge_gives_nan_cuda(cuda_calc, name):
    """Also in a replayed dense batch, whose charges are inputs of the graph. In a large packed batch the other
    structure turns ``nan`` too."""
    data, _ = _layout(name, "cuda")
    for _ in range(3):
        cuda_calc(data, forces=True)
    data["charge"] = data["charge"].clone()
    data["charge"][-1] = float("nan")
    for _ in range(3):
        out = cuda_calc(data, forces=True)
        assert out["energy"][-1].isnan()
        if name != "large batch":
            assert out["energy"][:-1].isfinite().all()
        assert out["forces"].reshape(-1, 3)[-1].isnan().all()
