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
