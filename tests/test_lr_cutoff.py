"""``set_lr_cutoff`` must reach the DSF and DFT-D3 kernels, not only their neighbor lists."""

import copy
import math
import warnings

import pytest
import torch

from aimnet.calculators import AIMNet2Calculator
from aimnet.calculators.ensemble import _adjustable_settings
from aimnet.modules import DFTD3, LRCoulomb

pytestmark = pytest.mark.filterwarnings("ignore:Switching to DSF Coulomb")


def _waters(periodic: bool = True) -> dict[str, torch.Tensor]:
    """Eight waters in a 6.2 Angstrom box: cutoffs of 5 and 8 Angstrom list different pairs."""
    water = torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    grid = torch.cartesian_prod(*[torch.arange(2.0)] * 3)
    coord = (water + 3.1 * grid[:, None]).flatten(0, 1)
    noise = torch.randn(coord.shape, generator=torch.Generator().manual_seed(0))
    data = {"coord": coord + 0.05 * noise, "numbers": torch.tensor([8, 1, 1] * 8), "charge": torch.zeros(1)}
    if periodic:
        data["cell"] = 6.2 * torch.eye(3)
    return data


def _calc(**kwargs) -> AIMNet2Calculator:
    return AIMNet2Calculator("aimnet2", **{"device": "cpu", **kwargs})


def _window(calc) -> tuple[float, float]:
    return calc.external_dftd3.smoothing_on, calc.external_dftd3.smoothing_off


def _list_cutoffs(calc) -> list[float | None]:
    return [None if x is None else x.cutoff for x in (calc._nblist_lr, calc._nblist_coulomb, calc._nblist_dftd3)]


def _assert_same_result(actual, expected):
    torch.testing.assert_close(actual["energy"], expected["energy"], rtol=0, atol=1e-4)
    torch.testing.assert_close(actual["forces"], expected["forces"], rtol=0, atol=1e-5)


@pytest.mark.parametrize(("before", "after"), [(8.0, 5.0), (5.0, 8.0)])
def test_dsf_matches_the_specific_setters(before, after):
    unified, specific = _calc(), _calc()
    unified.set_lrcoulomb_method("dsf", cutoff=before)
    old = unified(_waters(), forces=True)
    unified.set_lr_cutoff(after)
    specific.set_lrcoulomb_method("dsf", cutoff=after)
    specific.set_dftd3_cutoff(after)

    assert unified.external_coulomb.dsf_rc == unified.coulomb_cutoff == after
    assert unified.dftd3_cutoff == after
    assert _window(unified) == pytest.approx((0.8 * after, after))
    for state in (_window, _list_cutoffs, lambda c: (c.cutoff_lr, c.coulomb_cutoff, c.external_coulomb.dsf_rc)):
        assert state(unified) == pytest.approx(state(specific))
    result = unified(_waters(), forces=True)
    _assert_same_result(result, specific(_waters(), forces=True))
    assert abs(result["energy"] - old["energy"]).item() > 1e-2  # the cutoff matters for this system


def test_simple_moves_the_dispersion_window():
    unified, specific = _calc(), _calc()
    unified(_waters())  # the memoized state of the periodic switch to DSF must not survive the setter
    unified.set_lr_cutoff(5.0)
    specific.set_dftd3_cutoff(5.0)
    assert _window(unified) == pytest.approx(_window(specific))
    _assert_same_result(unified(_waters(), forces=True), specific(_waters(), forces=True))
    # The switch to DSF is scoped to the call and uses one radius for the list and the energy.
    assert unified.coulomb_method == "simple"
    assert unified._auto_dsf_state["_coulomb_cutoff"] == unified._auto_dsf_state["_external_coulomb_attrs"]["dsf_rc"]


@pytest.mark.parametrize("method", ["simple", "dsf", "ewald"])
def test_smoothing_fraction_is_kept(method):
    calc = _calc()
    calc.set_lrcoulomb_method(method)
    calc.set_dftd3_cutoff(12.0, smoothing_fraction=0.1)
    for cutoff in (6.0, 20.0, 10.0):
        calc.set_lr_cutoff(cutoff)
        assert _window(calc) == pytest.approx((0.9 * cutoff, cutoff))
    calc.set_dftd3_cutoff(12.0, smoothing_fraction=0.0)
    calc.set_lr_cutoff(6.0)
    assert _window(calc) == (6.0, 6.0)


@pytest.mark.parametrize("method", ["ewald", "pme"])
def test_ewald_and_pme_coulomb_is_untouched(method):
    unified, specific = _calc(), _calc()
    for calc in (unified, specific):
        calc.set_lrcoulomb_method(method, ewald_accuracy=1e-5)
    coulomb = {name: getattr(unified.external_coulomb, name) for name in ("method", "dsf_rc", "ewald_accuracy")}
    unified.set_lr_cutoff(5.0)
    specific.set_dftd3_cutoff(5.0)
    assert unified.coulomb_cutoff is None
    assert coulomb == {name: getattr(unified.external_coulomb, name) for name in coulomb}
    assert _window(unified) == pytest.approx(_window(specific))
    assert _list_cutoffs(unified) == _list_cutoffs(specific)
    _assert_same_result(unified(_waters(), forces=True), specific(_waters(), forces=True))


def test_infinite_cutoff_keeps_a_finite_dispersion_range():
    calc, default = _calc(), _calc()
    calc.set_lr_cutoff(5.0)
    calc.set_lr_cutoff(math.inf)
    assert calc.coulomb_cutoff == math.inf
    assert calc.dftd3_cutoff == 15.0
    assert _window(calc) == pytest.approx((12.0, 15.0))
    for periodic in (False, True):
        _assert_same_result(calc(_waters(periodic), forces=True), default(_waters(periodic), forces=True))


def _embedded_d3(coulomb: bool, **kwargs) -> AIMNet2Calculator:
    """``aimnet2`` with its DFT-D3 inside the model instead of outside."""
    model = copy.deepcopy(_calc().model)
    model.outputs["dftd3"] = DFTD3(s8=0.3908, a1=0.566, a2=3.128, **kwargs)
    return AIMNet2Calculator(model, device="cpu", needs_coulomb=coulomb, needs_dispersion=False)


@pytest.mark.parametrize("method", [None, "ewald"])
def test_infinite_cutoff_keeps_the_list_of_embedded_dispersion(method):
    calc, default = _embedded_d3(method is not None), _embedded_d3(method is not None)
    if method is not None:
        for each in (calc, default):
            each.set_lrcoulomb_method(method)
    calc.set_lr_cutoff(math.inf)
    assert calc.external_dftd3 is None
    assert calc.dftd3_cutoff == 15.0
    assert _list_cutoffs(calc) == _list_cutoffs(default) == [15.0, None, None]
    _assert_same_result(calc(_waters(), forces=True), default(_waters(), forces=True))


def test_infinite_cutoff_uses_the_largest_finite_dispersion_cutoff():
    calc = _embedded_d3(False, cutoff=18.0)
    calc.set_lr_cutoff(math.inf)
    assert calc.dftd3_cutoff == 18.0  # the fixed range of the embedded module
    calc.set_lr_cutoff(20.0)
    calc.set_lr_cutoff(math.inf)
    assert calc.dftd3_cutoff == 20.0  # the present list
    external = _calc()
    external.set_dftd3_cutoff(math.inf)
    external.set_lr_cutoff(math.inf)
    assert external.dftd3_cutoff == 15.0
    assert _window(external) == pytest.approx((12.0, 15.0))


@pytest.mark.parametrize("dispersion", ["external", "embedded"])
@pytest.mark.parametrize("method", ["ewald", "pme"])
def test_infinite_cutoff_with_ewald_or_pme_matches_the_specific_setters(method, dispersion):
    make = _calc if dispersion == "external" else (lambda: _embedded_d3(True))
    unified, specific = make(), make()
    unified.set_lrcoulomb_method(method)
    unified.set_lr_cutoff(math.inf)
    specific.set_dftd3_cutoff(15.0)
    specific.set_lrcoulomb_method(method)
    assert unified.cutoff_lr == specific.cutoff_lr == (15.0 if dispersion == "external" else None)
    assert _adjustable_settings(unified) == _adjustable_settings(specific)
    assert _list_cutoffs(unified) == _list_cutoffs(specific) == [15.0, None, None]


@pytest.mark.parametrize("cutoff", [0.0, -1.0, math.nan, math.inf])
def test_unusable_cutoff_raises_and_changes_nothing(cutoff):
    calc = _calc()
    calc.set_lrcoulomb_method("dsf", cutoff=8.0)
    with pytest.raises(ValueError, match="finite cutoff" if cutoff == math.inf else "must be positive"):
        calc.set_lr_cutoff(cutoff)
    assert calc.coulomb_cutoff == calc.external_coulomb.dsf_rc == 8.0
    assert (calc.dftd3_cutoff, *_window(calc)) == (15.0, 12.0, 15.0)


def _scripted(name: str, **attributes) -> torch.jit.ScriptModule:
    """A TorchScript module that, as in a legacy ``.jpt`` file, keeps only its class name and attributes."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        for key, value in attributes.items():
            setattr(self, key, value)

    return torch.jit.script(type(name, (torch.nn.Identity,), {"__init__": __init__})())


@pytest.mark.filterwarnings("ignore:`torch.jit.script`")
@pytest.mark.parametrize(
    ("make", "name"),
    [
        (lambda: LRCoulomb(key_in="charges", key_out="energy", method="dsf", dsf_rc=12.0), "LRCoulomb"),
        (lambda: DFTD3(s8=0.3908, a1=0.566, a2=3.128, cutoff=12.0), "DFTD3"),
        (lambda: _scripted("LRCoulomb", method="dsf", dsf_rc=12.0), "LRCoulomb"),
        (lambda: _scripted("DFTD3", smoothing_on=9.6, smoothing_off=12.0), "DFTD3"),
    ],
    ids=["dsf", "d3", "scripted-dsf", "scripted-d3"],
)
def test_embedded_module_with_a_larger_radius_warns(make, name):
    calc = _calc()
    calc.model = torch.nn.Sequential(make())
    with pytest.warns(UserWarning, match=rf"embedded {name} module with a fixed cutoff of 12 Angstrom"):
        calc.set_lr_cutoff(6.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        calc.set_lr_cutoff(12.0)


def test_models_without_embedded_long_range_modules_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _calc().set_lr_cutoff(4.0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph integration")
@pytest.mark.parametrize("coulomb", [True, False], ids=["simple", "dispersion-only"])
def test_cuda_graph_is_not_replayed_with_old_cutoffs(coulomb):
    data = _waters(periodic=False)
    graph, regular = _calc(device="cuda", cuda_graph=True), _calc(device="cuda", cuda_graph=False)
    if not coulomb:
        graph.external_coulomb = regular.external_coulomb = None
    try:
        for _ in range(3):
            old = graph(data, forces=True)
        captures = graph._cuda_graph.captures
        assert captures > 0
        for calc in (graph, regular):
            calc.set_lr_cutoff(4.0)
        expected = regular(data, forces=True)
        assert abs(expected["energy"] - old["energy"]).item() > 1e-2
        for _ in range(3):
            actual = graph(data, forces=True)
            torch.testing.assert_close(actual["energy"], expected["energy"], rtol=0, atol=5e-4)
            torch.testing.assert_close(actual["forces"], expected["forces"], rtol=2e-5, atol=1e-4)
        # Truncated Coulomb takes the regular path; dispersion alone is captured again with the new window.
        assert (graph._cuda_graph.captures > captures) == (not coulomb)
    finally:
        graph._cuda_graph.clear()
