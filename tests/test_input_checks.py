"""Inputs that ``AIMNet2Calculator`` must refuse because the model would return plausible, wrong numbers for them."""

import pytest
import torch

from aimnet.calculators import AIMNet2Calculator

METHANE = [[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]]
SPECIES = [6, 1, 1, 1, 1]
SUFFIXES = ("", "_lr", "_coulomb", "_dftd3")


@pytest.fixture(scope="module")
def calc():
    return AIMNet2Calculator("aimnet2", device="cpu")


@pytest.fixture(scope="module", params=[False, True], ids=["regular", "cuda_graph"])
def cuda_calc(request):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return AIMNet2Calculator("aimnet2", device="cuda", cuda_graph=request.param)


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


def test_flat_nbmat_check_runs_once_per_numbers_tensor(calc, monkeypatch):
    """The check reads the device, so an unchanged tensor is checked once; other rows or contents check again."""
    checked = []
    original = AIMNet2Calculator._check_mode1_rows

    def spy(numbers, rows):
        checked.append(rows)
        return original(numbers, rows)

    monkeypatch.setattr(AIMNet2Calculator, "_check_mode1_rows", staticmethod(spy))
    data = _with_rows(_methane(), 5)
    good = _neighbors([range(5)], 6)
    calc({**data, **good})
    calc({**data, "coord": data["coord"] * 1.01, **good})
    assert checked == [6]
    with pytest.raises(ValueError, match="mode-1"):
        calc({**data, **_neighbors([range(5)], 7)})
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
def test_nonfinite_coordinates_cuda(cuda_calc, name):
    """Raised on the first call, before a capture and instead of a replay, after which valid calls replay again."""
    data, bad = _layout(name, "cuda")
    data["coord"] = data["coord"] * 1.001  # a layout is keyed by its composition, not by its geometry
    graphs = cuda_calc._cuda_graph
    if graphs is not None:
        graphs.clear()

    def refused():
        for value in BAD_VALUES:
            for forces in (True, False):
                with pytest.raises(ValueError, match="Coordinates must be finite"):
                    cuda_calc(_spoil(data, bad, value), forces=forces)

    refused()
    expected = cuda_calc(data, forces=True)
    refused()
    cuda_calc(data, forces=True)
    if graphs is not None:
        captures, engines = graphs.captures, len(graphs._engines)
        assert engines == (0 if name == "flat" else 1)
    refused()
    actual = cuda_calc(data, forces=True)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=1e-3, rtol=1e-6)
    if graphs is not None:
        assert (graphs.captures, len(graphs._engines)) == (captures, engines)


@pytest.mark.gpu
def test_nonfinite_coordinates_other_requests_cuda(cuda_calc):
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
