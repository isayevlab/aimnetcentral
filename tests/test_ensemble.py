"""Tests for AIMNet2EnsembleCalculator with small, randomly initialized AIMNet2 models."""

import copy
import inspect
import json
import re
import weakref

import numpy as np
import pytest
import torch
import yaml

from aimnet.calculators import AIMNet2Calculator, AIMNet2EnsembleCalculator, model_registry
from aimnet.calculators.model_registry import get_family_policy, load_model_registry
from aimnet.calculators.resolve import classify_model_source
from aimnet.config import build_module

pytestmark = [
    pytest.mark.filterwarnings("ignore:AIMNet2Calculator instances from different families"),
    pytest.mark.filterwarnings("ignore:Switching to DSF Coulomb"),
]

FAMILY = "wb97m-d3"
SPECIES = [1, 6, 7, 8]
D3_PARAMS = {"s6": 1.0, "s8": 0.3908, "a1": 0.566, "a2": 3.128}

# Water, hydroxide, formaldehyde: different sizes and one net charge.
SYSTEMS = (
    ([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], [8, 1, 1], 0.0),
    ([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]], [8, 1], -1.0),
    ([[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.0, 0.94, -0.59], [0.0, -0.94, -0.59]], [6, 8, 1, 1], 0.0),
)


def _model_config(channels: int = 1) -> dict:
    module = "aimnet.modules."
    return {
        "class": "aimnet.models.AIMNet2",
        "kwargs": {
            "aev": {"rc_s": 5.0, "nshifts_s": 4},
            "nfeature": 4,
            "d2features": True,
            "ncomb_v": 4,
            "hidden": [[8], [8], [8]],
            "aim_size": 8,
            "num_charge_channels": channels,
            "outputs": {
                "energy_mlp": {
                    "class": module + "Output",
                    "kwargs": {"mlp": {"hidden": [8]}, "n_in": 8, "n_out": 1, "key_in": "aim", "key_out": "energy"},
                },
                "atomic_sum": {"class": module + "AtomicSum", "kwargs": {"key_in": "energy", "key_out": "energy"}},
            },
        },
    }


def _metadata(**changes) -> dict:
    return {
        "cutoff": 5.0,
        "needs_coulomb": True,
        "needs_dispersion": False,
        "coulomb_mode": "none",
        "implemented_species": SPECIES,
        "family": FAMILY,
        **changes,
    }


def _model(seed: int, *, channels: int = 1, metadata: dict | None = None, **changes) -> torch.nn.Module:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = build_module(_model_config(channels))
    model._metadata = _metadata(**changes) if metadata is None else metadata
    return model


def _calc(seed: int, *, options: dict | None = None, **kwargs) -> AIMNet2Calculator:
    return AIMNet2Calculator(_model(seed, **kwargs), device="cpu", **(options or {}))


@pytest.fixture(scope="module")
def ensemble() -> AIMNet2EnsembleCalculator:
    """Three members with different weights, shared by the tests that do not change settings."""
    return AIMNet2EnsembleCalculator([_model(seed) for seed in (1, 2, 3)], device="cpu")


def _single(index: int) -> dict[str, torch.Tensor]:
    coord, numbers, charge = SYSTEMS[index]
    return {"coord": torch.tensor(coord), "numbers": torch.tensor(numbers), "charge": torch.tensor([charge])}


def _flat(order=(0, 1, 2), mol_idx=None) -> dict[str, torch.Tensor]:
    parts = [_single(i) for i in order]
    ids = range(len(parts)) if mol_idx is None else mol_idx
    return {
        "coord": torch.cat([part["coord"] for part in parts]),
        "numbers": torch.cat([part["numbers"] for part in parts]),
        "mol_idx": torch.cat([torch.full((len(p["numbers"]),), i) for i, p in zip(ids, parts, strict=True)]),
        "charge": torch.cat([part["charge"] for part in parts]),
    }


def _padded(n_atoms: int = 6) -> dict[str, torch.Tensor]:
    coord, numbers = torch.zeros(3, n_atoms, 3), torch.zeros(3, n_atoms, dtype=torch.long)
    for row in range(3):
        part = _single(row)
        coord[row, : len(part["numbers"])] = part["coord"]
        numbers[row, : len(part["numbers"])] = part["numbers"]
    return {"coord": coord, "numbers": numbers, "charge": torch.tensor([s[2] for s in SYSTEMS])}


def _reference(ensemble: AIMNet2EnsembleCalculator, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Mean and sample standard deviation of one structure, written out from separate member calls."""
    results = [calc(data, forces=True) for calc in ensemble.calculators]
    m = len(results)
    out = {}
    for key in ("energy", "charges", "forces"):
        values = [result[key].detach().double() for result in results]
        mean = sum(values) / m
        out[key] = mean
        squares = sum((value - mean) ** 2 for value in values) / (m - 1)
        out[f"{key}_std"] = (squares.sum(-1) if key == "forces" else squares) ** 0.5
    out["max_force_std"] = out["forces_std"].max().reshape(1)
    return out


def _close(actual, expected, atol=1e-5):
    torch.testing.assert_close(actual.double(), expected.double(), atol=atol, rtol=1e-5)


# --- means and disagreement -----------------------------------------------------------------------------------------


def test_single_structure_matches_manual_statistics(ensemble):
    data = _single(2)
    out = ensemble(data, forces=True)
    expected = _reference(ensemble, data)
    assert set(out) == set(expected)
    for key, value in expected.items():
        assert out[key].shape == value.shape, key
        _close(out[key], value)
        assert value.abs().max() > 1e-3, f"{key} is too small to test anything"
    assert out["max_force_std"].shape == out["energy"].shape == (1,)


def test_two_members_with_equal_weights_agree_exactly():
    model = _model(1)
    ensemble = AIMNet2EnsembleCalculator([model, copy.deepcopy(model), copy.deepcopy(model)], device="cpu")
    out = ensemble(_flat(), forces=True)
    single = ensemble.calculators[0](_flat(), forces=True)
    for key in ("energy", "charges", "forces"):
        assert torch.equal(out[key], single[key])
        assert torch.count_nonzero(out[f"{key}_std"]) == 0
    assert out["max_force_std"].tolist() == [0.0, 0.0, 0.0]


def test_dense_batch_matches_separate_structures(ensemble):
    first = _single(2)
    second = {**first, "coord": first["coord"] * 1.05}
    batch = {
        "coord": torch.stack([first["coord"], second["coord"]]),
        "numbers": torch.stack([first["numbers"]] * 2),
        "charge": torch.zeros(2),
    }
    out = ensemble(batch, forces=True)
    assert out["energy_std"].shape == out["max_force_std"].shape == (2,)
    assert out["forces_std"].shape == (2, 4)
    for row, data in enumerate((first, second)):
        for key, value in _reference(ensemble, data).items():
            _close(out[key][row], value[0] if key in ("energy", "energy_std", "max_force_std") else value)
    assert out["max_force_std"][0] != out["max_force_std"][1]


def test_padded_batch_matches_separate_structures(ensemble):
    batch = _padded()
    out = ensemble(batch, forces=True)
    assert out["max_force_std"].shape == (3,)
    assert out["forces"].shape == (3, 6, 3)
    for row in range(3):
        n_atoms = len(SYSTEMS[row][1])
        for key, value in _reference(ensemble, _single(row)).items():
            if key in ("energy", "energy_std", "max_force_std"):
                _close(out[key][row], value[0])
            else:
                _close(out[key][row, :n_atoms], value)
                assert torch.count_nonzero(out[key][row, n_atoms:]) == 0


def test_padded_batch_with_inner_padding_and_an_empty_structure(ensemble):
    batch = _padded()
    oxygen, hydrogen = _single(1)["coord"]
    batch["numbers"][1] = torch.tensor([8, 0, 1, 0, 0, 0])
    batch["coord"][1, :4] = torch.stack([oxygen, oxygen, hydrogen, hydrogen / 2])  # padding on top of a real atom
    batch["numbers"][2] = 0  # padding only, with the coordinates of formaldehyde
    for request in ({"forces": True}, {"forces": True, "hessian": True}):
        out = ensemble(batch, **request)
        for row, real in ((0, [0, 1, 2]), (1, [0, 2])):
            for key, value in _reference(ensemble, _single(row)).items():
                if key in ("energy", "energy_std", "max_force_std"):
                    _close(out[key][row].reshape(1), value, atol=1e-4)
                else:
                    _close(out[key][row, real], value, atol=1e-4)
                    assert torch.count_nonzero(out[key][row]) == torch.count_nonzero(out[key][row, real])
        assert out["max_force_std"].shape == out["energy_std"].shape == out["energy"].shape
        for key, value in out.items():
            assert torch.count_nonzero(value[2]) == 0, key


@pytest.mark.parametrize("convert", ["scalar charge", "lists", "numpy"])
def test_plain_python_and_numpy_inputs(ensemble, convert):
    for data in (_single(1), _flat()):
        if convert == "lists":
            plain = {key: value.tolist() for key, value in data.items()}
        elif convert == "numpy":
            plain = {key: value.numpy() for key, value in data.items()}
            plain["coord"] = plain["coord"].astype(np.float64)
        else:
            charge = data["charge"][0].item()
            data["charge"] = torch.full_like(data["charge"], charge)
            plain = {**data, "charge": charge}
        expected, out = ensemble(data, forces=True), ensemble(plain, forces=True)
        assert out.keys() == expected.keys()
        for key, value in expected.items():
            assert torch.equal(out[key], value), key


@pytest.mark.parametrize("as_list", [False, True])
def test_flat_mol_idx_reports_disagreement_per_structure(ensemble, as_list):
    data = _flat()
    out = ensemble({**data, "mol_idx": data["mol_idx"].tolist()} if as_list else data, forces=True)
    assert out["energy"].shape == out["energy_std"].shape == out["max_force_std"].shape == (3,)
    for i in range(3):
        atoms = data["mol_idx"] == i
        for key, value in _reference(ensemble, _single(i)).items():
            _close(out[key][i] if out[key].shape[0] == 3 else out[key][atoms], value[0] if len(value) == 1 else value)
    assert len(set(out["max_force_std"].tolist())) == 3


def test_flat_mol_idx_with_padding_and_a_skipped_index(ensemble):
    data = _flat(order=(0, 2), mol_idx=(0, 2))  # nothing belongs to system 1
    data["charge"] = torch.zeros(3)
    data["coord"] = torch.cat([data["coord"], torch.zeros(1, 3)])
    data["numbers"] = torch.cat([data["numbers"], torch.tensor([0])])
    data["mol_idx"] = torch.cat([data["mol_idx"], torch.tensor([2])])
    out = ensemble(data, forces=True)
    expected = [_reference(ensemble, _single(i))["max_force_std"].item() for i in (0, 2)]
    _close(out["max_force_std"], torch.tensor([expected[0], 0.0, expected[1]]))
    assert out["energy_std"][1] == 0
    assert out["forces_std"][-1] == 0


def test_nonfinite_coordinates_raise(ensemble):
    data = _single(0)
    data["coord"][1, 0] = float("nan")
    with pytest.raises(ValueError, match="Coordinates must be finite"):
        ensemble(data, forces=True)


@pytest.mark.parametrize("with_padding_row", [False, True])
def test_flat_input_with_explicit_nbmat(ensemble, with_padding_row):
    # Two water molecules; each atom lists the other two, and row 6 is the padding row.
    water = _single(0)
    data = {
        "coord": torch.cat([water["coord"], water["coord"] * 1.05, torch.zeros(1, 3)]),
        "numbers": torch.tensor([8, 1, 1, 8, 1, 1, 0]),
        "mol_idx": torch.tensor([0, 0, 0, 1, 1, 1, 1]),
        "charge": torch.zeros(2),
    }
    if not with_padding_row:
        data = {key: value if key == "charge" else value[:-1] for key, value in data.items()}
    data["nbmat"] = torch.tensor([[1, 2], [0, 2], [0, 1], [4, 5], [3, 5], [3, 4], [6, 6]])
    data["nbmat_lr"] = data["nbmat"]
    out = ensemble(data, forces=True)
    assert out["max_force_std"].shape == (2,)
    for i, coord in enumerate((water["coord"], water["coord"] * 1.05)):
        _close(out["max_force_std"][i], _reference(ensemble, {**water, "coord": coord})["max_force_std"][0])


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
            ],
        ),
    ],
)
def test_nan_forces_of_one_structure_stay_visible(monkeypatch, device):
    ensemble = AIMNet2EnsembleCalculator([_model(1), _model(2)], device=device)

    def spoil(result):
        result["forces"][3] = float("nan")  # the first atom of hydroxide; its second atom stays finite
        return result

    _patch_result(monkeypatch, ensemble.calculators[1], spoil)
    out = ensemble(_flat(), forces=True)
    assert out["max_force_std"].isnan().tolist() == [False, True, False]


@pytest.mark.parametrize("layout", ["single", "batch", "padded", "flat"])
def test_hessian_layouts_follow_the_single_calculator(ensemble, layout):
    data = {
        "single": _single(0),
        "batch": {key: torch.stack([value] * 2) for key, value in _single(0).items() if key != "charge"},
        "padded": _padded(),
        "flat": _flat(),
    }[layout]
    data.setdefault("charge", torch.zeros(2))
    out = ensemble(data, forces=True, hessian=True)
    members = [calc(data, forces=True, hessian=True) for calc in ensemble.calculators]
    assert set(out) == set(members[0]) | {"energy_std", "charges_std", "forces_std", "max_force_std"}
    for key in members[0]:
        if layout == "flat":
            assert isinstance(out[key], list)
            for i in range(3):
                _close(out[key][i], sum(member[key][i].detach().double() for member in members) / 3, atol=1e-4)
        else:
            _close(out[key], sum(member[key].detach().double() for member in members) / 3, atol=1e-4)
    if layout == "flat":
        assert [value.shape for value in out["max_force_std"]] == [value.shape for value in out["energy"]]
        largest = torch.cat(out["max_force_std"])
    else:
        assert out["max_force_std"].shape == out["energy"].shape
        largest = out["max_force_std"].flatten()
    rows = [0, 0] if layout == "batch" else range(len(largest))
    _close(largest, torch.cat([_reference(ensemble, _single(i))["max_force_std"] for i in rows]), atol=1e-4)


@pytest.mark.parametrize("layout", ["single", "padded", "flat"])
def test_hessian_request_alone_reports_the_disagreement_of_the_forces(ensemble, layout):
    # A single calculator returns the forces with every Hessian, so the ensemble adds their disagreement as well.
    data = {"single": _single(0), "padded": _padded(), "flat": _flat()}[layout]
    keys = ensemble.calculators[0](data, hessian=True).keys()
    assert keys == {"energy", "charges", "forces", "hessian"}
    out = ensemble(data, hessian=True)
    assert out.keys() == keys | {"energy_std", "charges_std", "forces_std", "max_force_std"}
    both = ensemble(data, forces=True, hessian=True)
    for key in ("forces_std", "max_force_std"):
        torch.testing.assert_close(out[key], both[key])
    assert min(value.min() for value in out["max_force_std"]) > 1e-3


def test_ragged_hessian_with_a_system_without_atoms(ensemble):
    data = _flat(order=(0, 2), mol_idx=(0, 2))
    data["charge"] = torch.zeros(3)
    out = ensemble(data, forces=True, hessian=True)
    assert out["forces_std"][1].shape == (0,)
    assert out["max_force_std"][1].tolist() == [0.0]
    assert out["max_force_std"][0] > 0


def test_stress_is_averaged_without_a_std():
    ensemble = AIMNet2EnsembleCalculator([_calc(1), _calc(2)])
    data = {**_flat(), "cell": torch.eye(3) * 12.0}
    out = ensemble(data, forces=True, stress=True)
    members = [calc(data, stress=True)["stress"].double() for calc in ensemble.calculators]
    assert out["stress"].shape == (3, 3, 3)
    _close(out["stress"], (members[0] + members[1]) / 2)
    assert "stress_std" not in out
    assert ensemble.coulomb_method == "simple"  # the periodic switch lasts for one evaluation


def test_spin_polarized_members_report_spin_charges():
    ensemble = AIMNet2EnsembleCalculator([_model(1, channels=2), _model(2, channels=2)], device="cpu")
    assert ensemble.is_nse
    data = {**_single(0), "mult": torch.tensor([3.0])}
    out = ensemble(data)
    values = torch.stack([calc(data)["spin_charges"] for calc in ensemble.calculators]).double()
    _close(out["spin_charges"], values.mean(0))
    _close(out["spin_charges_std"], (values[0] - values[1]).abs() / 2**0.5)  # sample std of two values
    assert out["spin_charges_std"].max() > 1e-4


def test_outputs_have_no_graph_and_member_graphs_are_released(ensemble, monkeypatch):
    raw = []
    for calc in ensemble.calculators:

        def spy(*args, _eval=calc.eval, **kwargs):
            assert all(reference() is None for reference in raw), "an earlier member's graph is still alive"
            result = _eval(*args, **kwargs)
            assert result["energy"].grad_fn is not None
            raw.append(weakref.ref(result["energy"]))
            return result

        monkeypatch.setattr(calc, "eval", spy)
    data = _single(0)
    data["coord"].requires_grad_(True)
    for request in ({"forces": True}, {"hessian": True}):
        assert not any(value.requires_grad for value in ensemble(data, **request).values())
    assert len(raw) == 6


def test_each_member_gets_its_own_copy_of_the_input(ensemble, monkeypatch):
    seen = []
    for calc in ensemble.calculators:

        def spy(data, *args, _eval=calc.eval, **kwargs):
            assert "scratch" not in data
            data["scratch"] = 1
            seen.append(data)
            return _eval(data, *args, **kwargs)

        monkeypatch.setattr(calc, "eval", spy)
    data = _padded()
    before = {key: value.clone() for key, value in data.items()}
    ensemble(data, forces=True)
    assert len({id(entry) for entry in [data, *seen]}) == 4
    assert data.keys() == before.keys()
    assert all(torch.equal(data[key], value) for key, value in before.items())
    assert not data["coord"].requires_grad


# --- member outputs -------------------------------------------------------------------------------------------------


def _patch_result(monkeypatch, calc, change):
    evaluate = calc.eval

    def patched(*args, **kwargs):
        return change(evaluate(*args, **kwargs))

    monkeypatch.setattr(calc, "eval", patched)


def test_member_std_outputs_are_replaced(ensemble, monkeypatch):
    expected = ensemble(_single(0))
    fake = {"energy_std": torch.tensor([99.0]), "stress_std": torch.ones(3, 3)}
    _patch_result(monkeypatch, ensemble.calculators[0], lambda result: {**result, **fake})
    out = ensemble(_single(0))
    assert set(out) == set(expected)
    assert torch.equal(out["energy_std"], expected["energy_std"])


@pytest.mark.parametrize("key", ["forces", "charges"])
def test_missing_output_raises(ensemble, monkeypatch, key):
    calc = ensemble.calculators[1]
    _patch_result(monkeypatch, calc, lambda result: {k: v for k, v in result.items() if k != key})
    with pytest.raises(ValueError, match=rf"Output '{key}' is missing from member 1"):
        ensemble(_single(0), forces=True)


def test_requested_output_missing_from_every_member_raises(ensemble, monkeypatch):
    for calc in ensemble.calculators:
        _patch_result(monkeypatch, calc, lambda result: {k: v for k, v in result.items() if k != "forces"})
    with pytest.raises(ValueError, match="Output 'forces' is missing from member 0"):
        ensemble(_single(0), forces=True)


@pytest.mark.parametrize("hessian", [False, True])
@pytest.mark.parametrize("layout", ["single", "batch", "one row", "padded", "flat", "skipped index"])
def test_forces_without_energy_in_keys_out(layout, hessian):
    row = {key: value[None] for key, value in _single(0).items() if key != "charge"}
    data = {
        "single": _single(0),
        "batch": {key: torch.cat([value] * 2) for key, value in row.items()},
        "one row": row,
        "padded": _padded(),
        "flat": _flat(),
        "skipped index": {**_flat(order=(0, 2), mol_idx=(0, 2)), "charge": torch.zeros(3)},
    }[layout]
    data.setdefault("charge", torch.zeros(len(data["coord"])))
    ensemble = AIMNet2EnsembleCalculator([_model(1), _model(2)], device="cpu")
    expected = ensemble(data, forces=True, hessian=hessian)
    keys = ["forces", "hessian"] if hessian else ["forces"]
    for calc in ensemble.calculators:
        calc.keys_out = keys
        assert calc(data, forces=True, hessian=hessian).keys() == set(keys)
    out = ensemble(data, forces=True, hessian=hessian)
    assert out.keys() == {*keys, "forces_std", "max_force_std"}
    for key, value in out.items():
        torch.testing.assert_close(value, expected[key], check_dtype=False)  # also compares the shapes


def test_energy_missing_from_one_member_raises():
    ensemble = AIMNet2EnsembleCalculator([_model(1), _model(2)], device="cpu")
    ensemble.calculators[1].keys_out = ["charges", "forces"]
    with pytest.raises(ValueError, match="Output 'energy' is missing from member 1"):
        ensemble(_single(0), forces=True)


def test_non_floating_outputs_must_agree(ensemble, monkeypatch):
    for calc in ensemble.calculators:
        _patch_result(monkeypatch, calc, lambda result: {**result, "flag": torch.tensor([1, 2])})
    assert ensemble(_single(0))["flag"].tolist() == [1, 2]
    _patch_result(monkeypatch, ensemble.calculators[2], lambda result: {**result, "flag": torch.tensor([1, 3])})
    with pytest.raises(ValueError, match=r"disagree on .* output 'flag'"):
        ensemble(_single(0))


@pytest.mark.parametrize("key", ["aim", "a"])
@pytest.mark.parametrize("layout", ["single", "padded", "ragged Hessian"])
def test_learned_features_are_not_averaged(key, layout):
    ensemble = AIMNet2EnsembleCalculator([_model(1), _model(2)], device="cpu")
    data = {"single": _single(0), "padded": _padded(), "ragged Hessian": _flat()}[layout]
    request = {"hessian": layout == "ragged Hessian"}
    assert "energy_std" in ensemble(data, **request)
    for calc in ensemble.calculators:  # as a caller would who wants the features
        calc.keys_out = [*calc.keys_out, key]
        calc.atom_feature_keys = [*calc.atom_feature_keys, key]
        assert key in calc(data, **request)
    with pytest.raises(ValueError, match=rf"Output '{key}' cannot be averaged.*ensemble\.calculators"):
        ensemble(data, **request)


def test_every_standard_output_is_averaged():
    from aimnet.calculators import ensemble

    assert set(ensemble._AVERAGED) == set(AIMNet2Calculator.keys_out)


def test_different_output_shapes_raise(ensemble, monkeypatch):
    # Without the check, a (1,) result would broadcast against the others.
    _patch_result(monkeypatch, ensemble.calculators[1], lambda result: {**result, "charges": result["charges"][:1]})
    with pytest.raises(ValueError, match=r"disagree on the shape .* output 'charges'"):
        ensemble(_single(0))


# --- sources --------------------------------------------------------------------------------------------------------


def test_classify_every_registry_name(monkeypatch):
    registry = load_model_registry()
    monkeypatch.setattr(model_registry, "load_model_registry", lambda: registry)  # parse the file once
    for key, entry in registry["models"].items():
        source = classify_model_source(key)
        assert (source.kind, source.registry_name, source.family) == ("registry_member", key, entry["family"])
    family_aliases = {alias for alias in registry["aliases"] if classify_model_source(alias).kind == "registry_family"}
    assert family_aliases == {
        *("aimnet2", "aimnet2-wb97m", "aimnet2-b973c", "aimnet2-2025", "aimnet2-nse", "aimnet2-pd", "aimnet2-rxn"),
        *("aimnet2_wb97m", "aimnet2_b973c", "aimnet2_2025", "aimnet2nse", "aimnet2pd", "aimnet2rxn"),
    }
    for alias, key in registry["aliases"].items():
        source = classify_model_source(alias)
        assert source.kind in ("registry_family", "registry_member")
        assert (source.registry_name, source.family) == (key, registry["models"][key]["family"])
    for family in registry["families"]:
        source = classify_model_source(family)
        assert (source.kind, source.registry_name, source.family) == ("registry_family", None, family)


def test_classify_paths_and_repos(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "org").mkdir()
    (tmp_path / "org" / "model").touch()
    for name in ("aimnet2", FAMILY):
        (tmp_path / name).mkdir()
    expected = {
        "aimnet2": "registry_family",  # registry names win over local paths
        "./aimnet2": "local_directory",
        FAMILY: "local_directory",  # a bare tag is not a name the single calculator knows
        "./missing.pt": "local_file",
        str(tmp_path / "org" / "model"): "local_file",
        "org/model": "local_file",
        "org": "local_directory",
        "org/other": "hf_repo",
        "missing": "unknown",
    }
    assert {name: classify_model_source(name).kind for name in expected} == expected


@pytest.fixture
def loaded(monkeypatch):
    """Replace registry loading by tiny models and record which registry keys are loaded."""
    from aimnet.calculators import resolve

    names = []

    def load(path, device):
        names.append(path)
        model = _model(len(names), family=None)
        return model, model._metadata

    monkeypatch.setattr(resolve, "get_model_path", lambda name: name)
    monkeypatch.setattr(resolve, "_load_registry_model", load)
    return names


@pytest.mark.parametrize("name", ["aimnet2", "aimnet2_wb97m", FAMILY])
def test_family_name_expands_to_all_members(loaded, name):
    ensemble = AIMNet2EnsembleCalculator(name, device="cpu")
    assert loaded == [f"aimnet2-wb97m-d3_{i}" for i in range(4)]
    assert len(ensemble.calculators) == 4
    assert ensemble.metadata["family"] == FAMILY


def test_members_select_by_index(loaded):
    AIMNet2EnsembleCalculator("aimnet2_2025", members=[2, 0], device="cpu", nb_threshold=7)
    assert loaded == ["aimnet2-b973c-2025-d3_2", "aimnet2-b973c-2025-d3_0"]


def test_calculator_kwargs_reach_every_member(loaded):
    ensemble = AIMNet2EnsembleCalculator("aimnet2", members=[0, 1], device="cpu", nb_threshold=7, needs_coulomb=False)
    assert [calc.nb_threshold for calc in ensemble.calculators] == [7, 7]
    assert not any(calc.has_external_coulomb for calc in ensemble.calculators)


@pytest.mark.parametrize("name", ["aimnet2-wb97m-d3_2", "aimnet2_wb97m_d3_2", "aimnet2-wb97m-d3_0"])
def test_single_member_name_raises(loaded, name):
    with pytest.raises(ValueError, match=rf"names a single model\. Pass a list .* models='{FAMILY}'"):
        AIMNet2EnsembleCalculator(name)
    assert loaded == []


@pytest.mark.parametrize(
    ("models", "kwargs", "error", "message"),
    [
        ("aimnet2", {"members": [1]}, ValueError, "at least two members .* got 1"),
        ("aimnet2", {"members": []}, ValueError, "at least two members .* got 0"),
        ("aimnet2", {"members": [0, 4]}, ValueError, "index 4 is out of range .* 0 to 3"),
        ("aimnet2", {"members": [0, -1]}, ValueError, "index -1 is out of range"),
        ("aimnet2", {"members": [1, 1]}, ValueError, "Duplicate ensemble members"),
        ("aimnet2", {"members": [0, True]}, TypeError, "must contain integers"),
        ("aimnet2", {"members": [0, 1.0]}, TypeError, "must contain integers"),
        ("aimnet2", {"members": torch.tensor([False, True])}, TypeError, "must contain integers"),
        ("aimnet2", {"members": [torch.tensor(0), torch.tensor(True)]}, TypeError, "must contain integers"),
        ("aimnet2", {"members": np.array([False, True])}, TypeError, "must contain integers"),
        ("aimnet2", {"members": "01"}, TypeError, "sequence of integers"),
        ("aimnet2", {"members": 2}, TypeError, "sequence of integers"),
        ("aimnet2", {"ensemble_member": 1}, ValueError, "use members="),
        ("missing", {}, ValueError, "not a registry family"),
        ("./missing.pt", {}, ValueError, r"'\./missing\.pt' does not exist"),
        ("./missing_dir", {}, ValueError, r"'\./missing_dir' does not exist"),
        (["aimnet2", "aimnet2-wb97m-d3_1"], {"members": [0, 1]}, ValueError, "with a sequence"),
        ([], {}, ValueError, "at least two members"),
        (["aimnet2"], {}, ValueError, "at least two members"),
        (["aimnet2", "aimnet2-wb97m-d3_0"], {}, ValueError, "Duplicate ensemble members"),
        (["aimnet2", FAMILY], {}, ValueError, "is the family tag"),
        (["aimnet2", "org/repo"], {}, ValueError, r"Hugging Face repo or directory.* allow_unknown_family=True when"),
        (["ck/a.pt", "ck/c.pt"], {}, ValueError, r"'ck/a\.pt'.* no local file or directory .* Hugging Face repo"),
        (["aimnet2", "missing"], {}, ValueError, "neither a registry model nor"),
        (["aimnet2", 3], {}, TypeError, "Member 1 is a int"),
        ({"aimnet2"}, {}, TypeError, "string or a sequence"),
        (["aimnet2", "aimnet2-b973c"], {}, ValueError, "must belong to one family"),
        (["aimnet2", "aimnet2-b973c"], {"allow_unknown_family": True}, ValueError, "must belong to one family"),
    ],
)
def test_invalid_sources_raise_before_loading(loaded, models, kwargs, error, message):
    with pytest.raises(error, match=message):
        AIMNet2EnsembleCalculator(models, **kwargs)
    assert loaded == []


def test_single_existing_file_raises(tmp_path):
    path = _write_file(tmp_path / "a.pt", 1)
    with pytest.raises(ValueError, match=r"is a single model file.*pass a list of files"):
        AIMNet2EnsembleCalculator(path)


@pytest.mark.parametrize("members", [torch.tensor([2, 0]), np.array([2, 0])])
def test_members_accepts_integer_arrays(loaded, members):
    AIMNet2EnsembleCalculator("aimnet2", members=members, device="cpu")
    assert loaded == ["aimnet2-wb97m-d3_2", "aimnet2-wb97m-d3_0"]


@pytest.mark.parametrize("family", list(load_model_registry()["families"]))
def test_local_folder_that_hides_a_family_tag(tmp_path, monkeypatch, family):
    monkeypatch.chdir(tmp_path)
    (tmp_path / family).mkdir()
    message = rf"config.json not found in {family}\..* also a registry family.* models='([^']+)' .*another directory"
    with pytest.raises(FileNotFoundError) as error:
        AIMNet2EnsembleCalculator(family)
    found = re.search(message, str(error.value))
    assert found, error.value
    source = classify_model_source(found.group(1))
    assert (source.kind, source.family) == ("registry_family", family)
    with pytest.raises(FileNotFoundError) as error:  # an explicit path cannot mean the tag
        AIMNet2EnsembleCalculator(f"./{family}")
    assert "registry" not in str(error.value)


def test_bare_module_or_calculator_raises():
    with pytest.raises(TypeError, match="single AIMNet2;"):
        AIMNet2EnsembleCalculator(_model(1))
    with pytest.raises(TypeError, match="single AIMNet2Calculator;"):
        AIMNet2EnsembleCalculator(_calc(1))


def _write_file(path, seed: int, **changes) -> str:
    model = _model(seed)
    metadata = {**_metadata(needs_coulomb=False, has_embedded_lr=False), "d3_params": None, **changes}
    config = yaml.safe_dump(_model_config(), sort_keys=False)
    torch.save({"format_version": 2, "model_yaml": config, "state_dict": model.state_dict(), **metadata}, path)
    return str(path)


def test_duplicate_members_raise(tmp_path, monkeypatch):
    model, calc = _model(1), _calc(2)
    path = _write_file(tmp_path / "a.pt", 1)
    (tmp_path / "link.pt").symlink_to(path)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("AIMNET_CACHE_DIR", str(cache))
    pairs = [
        [model, model],
        [calc, calc],
        [calc, calc.model],  # the module inside the calculator
        [path, str(tmp_path / "link.pt")],
        ["aimnet2", str(cache / "aimnet2_wb97m_d3_0.pt")],  # the cached file of that registry model
    ]
    for models in pairs:
        with pytest.raises(ValueError, match="Duplicate ensemble members"):
            AIMNet2EnsembleCalculator(models)


@pytest.mark.parametrize("order", ["calculator first", "module first", "two calculators"])
def test_refusing_a_duplicate_leaves_the_training_state(order):
    model = _model(1)
    calc = AIMNet2Calculator(model, device="cpu", train=True)
    trainable = sum(parameter.requires_grad for parameter in model.parameters())
    assert calc.model is model
    assert trainable > 0
    second = AIMNet2Calculator(model, device="cpu", train=True) if order == "two calculators" else model
    with pytest.raises(ValueError, match="Duplicate ensemble members"):
        AIMNet2EnsembleCalculator([second, calc] if order == "module first" else [calc, second])
    assert model.training
    assert sum(parameter.requires_grad for parameter in model.parameters()) == trainable


@pytest.mark.parametrize("options", [{"device": "cpu"}, {"nb_threshold": 5}])
def test_options_for_built_calculators_raise(options):
    with pytest.raises(ValueError, match=rf"{next(iter(options))} cannot be applied to member 1"):
        AIMNet2EnsembleCalculator([_model(1), _calc(2)], **options)


def test_local_files_as_members(tmp_path):
    paths = [_write_file(tmp_path / f"{seed}.pt", seed) for seed in (1, 2)]
    ensemble = AIMNet2EnsembleCalculator(paths, device="cpu")
    values = torch.stack([AIMNet2Calculator(path, device="cpu")(_single(0))["energy"] for path in paths])
    torch.testing.assert_close(ensemble(_single(0))["energy"], values.mean(0))


# --- Hugging Face repos and directories -----------------------------------------------------------------------------


def _write_repo(path, seeds, **config):
    save_file = pytest.importorskip("safetensors.torch").save_file
    path.mkdir(parents=True)
    for index, seed in enumerate(seeds):
        save_file(_model(seed).state_dict(), str(path / f"ensemble_{index}.safetensors"))
    metadata = {"format_version": 2, **_metadata(needs_coulomb=False, family=None)}
    metadata = {
        "model_yaml": yaml.safe_dump(_model_config(), sort_keys=False),
        "ensemble_size": len(seeds),
        **metadata,
        **config,
    }
    (path / "config.json").write_text(json.dumps({k: v for k, v in metadata.items() if v is not None}))
    return str(path)


def _energies(seeds) -> torch.Tensor:
    return torch.stack([_calc(seed, needs_coulomb=False)(_single(0))["energy"] for seed in seeds])


@pytest.mark.hf
def test_local_directory_expands_to_the_declared_members(tmp_path):
    source = _write_repo(tmp_path / "repo", [1, 2, 3], family_name="aimnet2-wb97m-d3")
    out = AIMNet2EnsembleCalculator(source, device="cpu")(_single(0))
    torch.testing.assert_close(out["energy"], _energies([1, 2, 3]).mean(0))
    out = AIMNet2EnsembleCalculator(source, members=[0, 2], device="cpu")(_single(0))
    torch.testing.assert_close(out["energy"], _energies([1, 3]).mean(0))
    with pytest.raises(ValueError, match="index 3 is out of range"):
        AIMNet2EnsembleCalculator(source, members=[0, 3])
    with pytest.raises(ValueError, match="Duplicate ensemble members"):
        AIMNet2EnsembleCalculator(source, members=[1, 1])


@pytest.mark.hf
@pytest.mark.parametrize(
    ("config", "kwargs", "message"),
    [
        ({}, {}, "family of .* is unknown"),
        ({"ensemble_size": None, "family_name": "x"}, {}, "declares neither"),
        ({"member_names": ["a", "b", "c"]}, {}, "ensemble_size 2 but lists 3"),
        ({"ensemble_size": True}, {}, "positive integer"),
        ({"member_names": ["aimnet2", "aimnet2-b973c"]}, {"allow_unknown_family": True}, "mixes model families"),
        ({"member_names": ["aimnet2", "aimnet2-wb97m-d3_1"], "family": "nse"}, {}, "mixes model families"),
        *(  # a tag outside the registry next to registry members is a contradiction, not an unknown family
            (
                {"member_names": ["aimnet2", "aimnet2-wb97m-d3_1"], "family": tag},
                {"allow_unknown_family": True},
                "mixes",
            )
            for tag in ("my-models", "")
        ),
        ({"member_names": ["aimnet2", "other"], "family_name": "x"}, {}, "family of .* is unknown"),
    ],
)
def test_inconsistent_repo_declarations_raise(tmp_path, config, kwargs, message):
    source = _write_repo(tmp_path / "repo", [1, 2], **config)
    with pytest.raises(ValueError, match=message):
        AIMNet2EnsembleCalculator(source, device="cpu", **kwargs)


@pytest.mark.hf
@pytest.mark.parametrize(
    "config",
    [
        *({"family_name": name} for name in ("my-models", "")),
        *({"family": tag} for tag in ("my-models", "")),
        {"family": "my-models", "family_name": FAMILY},  # the explicit field decides
    ],
)
def test_repo_family_outside_the_registry_is_unknown(tmp_path, config):
    source = _write_repo(tmp_path / "repo", [1, 2], **config)
    advice = "Record 'family' in the model metadata"
    if config.get("family"):  # already recorded, so that advice would not help
        advice = r"records 'my-models', which is not a registry family \(.*rxn.*\)\. Pass allow_unknown_family=True to"
    with pytest.raises(ValueError, match=rf"family of member 0 .* is unknown.*{advice}"):
        AIMNet2EnsembleCalculator(source, device="cpu")
    AIMNet2EnsembleCalculator(source, device="cpu", allow_unknown_family=True)


@pytest.mark.hf
@pytest.mark.parametrize("field", ["family", "family_name"])
@pytest.mark.parametrize("value", [["a"], 3, {}])
def test_repo_family_of_a_wrong_type_raises(tmp_path, field, value):
    source = _write_repo(tmp_path / "repo", [1, 2], **{field: value})
    with pytest.raises(ValueError, match=f"field '{field}' must be a string"):
        AIMNet2EnsembleCalculator(source, device="cpu", allow_unknown_family=True)


@pytest.mark.hf
@pytest.mark.parametrize(
    "config",
    [
        {"family": FAMILY},
        *({"family_name": name} for name in (FAMILY, f"aimnet2-{FAMILY}", "aimnet2-2025")),
        *({"family": tag} for tag in (f"aimnet2-{FAMILY}", FAMILY.upper(), "aimnet2-wb97m")),
        {"member_names": ["aimnet2", "aimnet2_wb97m_d3_1"]},
        {"member_names": ["aimnet2", "aimnet2_wb97m_d3_1"], "family": "aimnet2"},
    ],
)
def test_repo_that_names_a_registry_family_is_accepted(tmp_path, config):
    source = _write_repo(tmp_path / "repo", [1, 2], **config)
    assert len(AIMNet2EnsembleCalculator(source, device="cpu").calculators) == 2


FAMILIES_WITH_RULES = [name for name, rules in load_model_registry()["families"].items() if rules]


@pytest.mark.hf
@pytest.mark.parametrize("family", FAMILIES_WITH_RULES)
@pytest.mark.parametrize("route", ["member_names", "family_name"])
def test_repo_must_record_the_rules_of_its_family(tmp_path, family, route):
    names = {
        "member_names": {"member_names": list(get_family_policy(family).members[:2])},
        "family_name": {"family_name": f"aimnet2-{family}"},
    }[route]
    source = _write_repo(tmp_path / "old", [1, 2], **names)
    for allow in (False, True):
        with pytest.raises(ValueError, match=rf"does not record the rules .*models='{family}'.*records 'family'"):
            AIMNet2EnsembleCalculator(source, device="cpu", allow_unknown_family=allow)

    source = _write_repo(tmp_path / "new", [1, 2], family=family, **names)
    ensemble = AIMNet2EnsembleCalculator(source, device="cpu")
    policy = get_family_policy(family)
    assert ensemble.metadata["family"] == family
    assert ensemble.metadata["supports_charged_systems"] is policy.supports_charged_systems
    assert ensemble.has_external_dftd3 == (policy.posthoc_d3_params is not None)


@pytest.mark.hf
@pytest.mark.parametrize("family", FAMILIES_WITH_RULES)
@pytest.mark.parametrize(
    "config",
    [
        lambda family, member: {"member_names": [member, "other"]},
        lambda family, member: {"member_names": [member, "other"], "family_name": "my-models"},
        lambda family, member: {"family": "my-models", "family_name": family},
        lambda family, member: {"family": FAMILY, "family_name": family},
        lambda family, member: {"family": f"aimnet2-{family}"},
        lambda family, member: {"family": f"aimnet2_{family}"},
        lambda family, member: {"family": family.upper()},
        lambda family, member: {"family": f"aimnet2-{family}", "member_names": [member, "other"]},
        lambda family, member: {"member_names": [member.upper(), "other"]},
        lambda family, member: {"family_name": f"AIMNet2-{family}"},
    ],
    ids=[
        *("mixed names", "mixed names and family_name", "custom tag", "other tag", "prefixed tag", "underscore tag"),
        *("upper-case tag", "prefixed tag and mixed names", "upper-case member", "mixed-case family_name"),
    ],
)
def test_repo_that_mentions_a_family_must_follow_its_rules(tmp_path, family, config):
    source = _write_repo(tmp_path / "repo", [1, 2], **config(family, get_family_policy(family).members[0]))
    for allow in (False, True):
        with pytest.raises(
            ValueError, match=rf"family '{family}' but does not record the rules .*'family': '{family}'"
        ):
            AIMNet2EnsembleCalculator(source, device="cpu", allow_unknown_family=allow)


@pytest.mark.hf
@pytest.mark.parametrize("family", FAMILIES_WITH_RULES)
def test_repo_that_records_its_family_may_use_other_names(tmp_path, family):
    names = {"member_names": [get_family_policy(family).members[0], "other"], "family_name": "my-models"}
    source = _write_repo(tmp_path / "repo", [1, 2], family=family, **names)
    assert AIMNet2EnsembleCalculator(source, device="cpu").metadata["family"] == family


def test_the_registry_has_a_family_with_rules():
    assert "rxn" in FAMILIES_WITH_RULES  # otherwise the test above checks nothing


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """A Hub with one repository, which answers to every id; returns a function that writes it."""
    from aimnet.calculators import hf_hub

    path = tmp_path / "snapshots" / ("a" * 40)
    monkeypatch.setattr(hf_hub, "_snapshot_download", lambda **_: str(path))
    return lambda **config: _write_repo(path, [1, 2], **config)


@pytest.mark.hf
@pytest.mark.parametrize("family", FAMILIES_WITH_RULES)
@pytest.mark.parametrize("named", [False, True])
def test_official_repo_follows_the_rules_of_its_family(fake_hub, family, named):
    members = get_family_policy(family).members[:2]
    fake_hub(**({"family_name": f"aimnet2-{family}", "member_names": list(members)} if named else {}))
    ensemble = AIMNet2EnsembleCalculator(f"isayevlab/aimnet2-{family}", device="cpu")
    policy = get_family_policy(family)
    assert ensemble.metadata["family"] == family
    assert ensemble.metadata["supports_charged_systems"] is policy.supports_charged_systems
    assert ensemble.has_external_dftd3 == (policy.posthoc_d3_params is not None)


@pytest.mark.hf
def test_calculators_from_an_official_repo_can_be_listed(fake_hub):
    fake_hub(family_name="aimnet2-pd")
    repo = "isayevlab/aimnet2-pd"
    built = [AIMNet2Calculator(repo, ensemble_member=i, device="cpu") for i in (0, 1)]
    assert AIMNet2EnsembleCalculator(built).metadata["family"] == "pd"


@pytest.mark.hf
def test_calculators_from_official_repos_of_two_families_are_refused(fake_hub):
    fake_hub()  # without names in config.json, the repository name decides
    built = [AIMNet2Calculator(f"isayevlab/aimnet2-{tag}", device="cpu") for tag in ("pd", "wb97m-d3")]
    with pytest.raises(ValueError, match="must belong to one family"):
        AIMNet2EnsembleCalculator(built, allow_unknown_family=True)


@pytest.mark.hf
@pytest.mark.parametrize("repo", ["aimnet2-pd", "AIMNet2-PD"])
def test_official_repo_name_makes_the_family_known(fake_hub, repo):
    fake_hub()
    assert AIMNet2EnsembleCalculator(f"isayevlab/{repo}", device="cpu").metadata["family"] == "pd"


@pytest.mark.hf
def test_official_repo_with_contradictory_names_is_refused_before_loading(fake_hub, monkeypatch):
    from aimnet.calculators import hf_hub

    fake_hub(family_name="aimnet2-pd")
    monkeypatch.setattr(hf_hub, "_load_safetensors_file", lambda *_, **__: pytest.fail("weights were read"))
    monkeypatch.setattr(hf_hub, "load_from_hf_repo", lambda *_, **__: pytest.fail("a member was loaded"))
    with pytest.raises(ValueError, match="ambiguous energy scale"):
        AIMNet2EnsembleCalculator("isayevlab/aimnet2-wb97m-d3", device="cpu")


@pytest.mark.hf
@pytest.mark.parametrize("family", FAMILIES_WITH_RULES)
@pytest.mark.parametrize("local", [False, True], ids=["hub", "directory"])
@pytest.mark.parametrize("config", [{}, {"family_name": "my-models"}])
def test_other_repo_named_after_a_family_must_follow_its_rules(fake_hub, tmp_path, family, local, config):
    name = f"someone/aimnet2-{family}"
    source = _write_repo(tmp_path / name, [1, 2], **config) if local else name
    if not local:
        fake_hub(**config)
    for allow in (False, True):
        with pytest.raises(ValueError, match=rf"names the family '{family}' but does not record the rules"):
            AIMNet2EnsembleCalculator(source, device="cpu", allow_unknown_family=allow)


@pytest.mark.hf
def test_other_repo_name_alone_does_not_make_the_family_known(fake_hub):
    fake_hub()
    with pytest.raises(ValueError, match=r"family of .* is unknown"):
        AIMNet2EnsembleCalculator("someone/aimnet2-pd", device="cpu")
    ensemble = AIMNet2EnsembleCalculator("someone/aimnet2-pd", device="cpu", allow_unknown_family=True)
    assert ensemble.metadata["family"] is None


@pytest.mark.hf
@pytest.mark.parametrize("family", FAMILIES_WITH_RULES)
def test_recorded_family_decides_over_the_name_of_another_repo(fake_hub, family):
    fake_hub(family="my-models")
    ensemble = AIMNet2EnsembleCalculator(f"someone/aimnet2-{family}", device="cpu", allow_unknown_family=True)
    assert ensemble.metadata["family"] == "my-models"
    assert not ensemble.has_external_dftd3


@pytest.mark.hf
def test_local_copy_of_an_official_repo_is_accepted_with_a_warning(tmp_path):
    names = {"family_name": "aimnet2-pd", "member_names": ["aimnet2-pd_0", "aimnet2-pd_1"]}
    source = _write_repo(tmp_path / "isayevlab" / "aimnet2-pd", [1, 2], **names)
    with pytest.warns(UserWarning, match="does not record a family"):
        ensemble = AIMNet2EnsembleCalculator(source, device="cpu")
    assert ensemble.metadata["family"] is None


@pytest.fixture
def moving_hub(tmp_path, monkeypatch):
    """A Hub whose main branch advances to other weights every time it is resolved."""
    from aimnet.calculators import hf_hub

    commits = [f"{i:040x}" for i in range(1, 9)]
    for i, commit in enumerate(commits):
        _write_repo(tmp_path / "snapshots" / commit, [10 * i + 1, 10 * i + 2, 10 * i + 3], family_name=FAMILY)
    requested = []

    def snapshot_download(repo_id, allow_patterns, revision, token):
        requested.append((revision, token))
        moving = sum(entry[0] in (None, "main") for entry in requested) - 1
        return str(tmp_path / "snapshots" / (revision if revision in commits else commits[moving]))

    monkeypatch.setattr(hf_hub, "_snapshot_download", snapshot_download)
    return commits, requested


@pytest.mark.hf
@pytest.mark.parametrize("revision", [None, "main"])
def test_repo_members_come_from_one_revision(moving_hub, revision):
    commits, requested = moving_hub
    options = {"token": "hub", **({} if revision is None else {"revision": revision})}
    out = AIMNet2EnsembleCalculator("org/repo", device="cpu", **options)(_single(0))
    torch.testing.assert_close(out["energy"], _energies([1, 2, 3]).mean(0))
    assert requested[0] == (revision, "hub")
    assert set(requested[1:]) == {(commits[0], "hub")}


@pytest.mark.hf
def test_repo_without_a_known_commit_raises(tmp_path, monkeypatch):
    from aimnet.calculators import hf_hub

    path = _write_repo(tmp_path / "plain", [1, 2], family_name="x")
    monkeypatch.setattr(hf_hub, "_snapshot_download", lambda **_: path)
    with pytest.raises(ValueError, match="Could not determine the commit"):
        AIMNet2EnsembleCalculator("org/repo", device="cpu")


# --- compatibility --------------------------------------------------------------------------------------------------


def test_different_families_raise_even_with_opt_out():
    # These two families agree in species, Coulomb and dispersion settings, so only the tag tells them apart.
    models = [_calc(1, family="b973c-d3"), _calc(2, family="b973c-2025-d3")]
    for allow in (False, True):
        with pytest.raises(ValueError, match=r"one family.*b973c-d3.*b973c-2025-d3"):
            AIMNet2EnsembleCalculator(models, allow_unknown_family=allow)


@pytest.mark.parametrize("families", [(None, None), (FAMILY, None), ("my-models", None), ("", "")])
def test_unknown_family_needs_the_opt_out(families):
    models = [_calc(seed, family=family) for seed, family in enumerate(families)]
    with pytest.raises(ValueError, match=r"member 1 .* is unknown.*Record 'family'.*allow_unknown_family=True"):
        AIMNet2EnsembleCalculator(models)
    assert "energy_std" in AIMNet2EnsembleCalculator(models, allow_unknown_family=True)(_single(0))


def test_modules_with_the_same_custom_family_are_accepted():
    AIMNet2EnsembleCalculator([_model(1, family="my-models"), _model(2, family="my-models")], device="cpu")


def test_module_without_metadata_needs_the_opt_out():
    models = [_model(1), _model(2, metadata={}), _model(3)]
    del models[1]._metadata
    with pytest.raises(ValueError, match=r"family of member 1 .* is unknown"):
        AIMNet2EnsembleCalculator(models, device="cpu", needs_coulomb=False)
    ensemble = AIMNet2EnsembleCalculator(models, device="cpu", needs_coulomb=False, allow_unknown_family=True)
    assert ensemble.implemented_species == tuple(SPECIES)
    assert ensemble.metadata is None


def test_different_species_raise():
    with pytest.raises(ValueError, match=r"same elements: member 1 .*implemented_species \[1, 6\]"):
        AIMNet2EnsembleCalculator([_calc(1), _calc(2, implemented_species=[6, 1])], allow_unknown_family=True)
    with pytest.raises(ValueError, match=r"member 1 .*declares no implemented_species"):
        AIMNet2EnsembleCalculator([_calc(1), _calc(2, implemented_species=[])])
    shuffled = AIMNet2EnsembleCalculator([_calc(1), _calc(2, implemented_species=[8, 7, 6, 1])])
    assert shuffled.implemented_species == (1, 6, 7, 8)


def test_closed_shell_and_spin_polarized_members_raise():
    with pytest.raises(ValueError, match=r"is_nse is False for member 0 .* True for member 1"):
        AIMNet2EnsembleCalculator([_calc(1), _calc(2, channels=2)])


# The default radius and envelope, but the external module then adds the full Coulomb energy.
SR_EMBEDDED = {
    "coulomb_mode": "sr_embedded",
    "coulomb_sr_rc": 4.6,
    "coulomb_sr_envelope": "exp",
    "has_embedded_lr": True,
}


def _dispersion(seed, **params):
    return _calc(seed, needs_dispersion=True, d3_params={**D3_PARAMS, **params})


@pytest.mark.parametrize(
    ("make", "setting"),
    [
        (lambda: [_calc(1), _calc(2, cutoff=4.5)], "cutoff"),
        (lambda: [_calc(1), _calc(2, options={"nb_threshold": 5})], "nb_threshold"),
        (lambda: [_calc(1), _calc(2, needs_coulomb=False)], "external Coulomb short-range part"),
        (lambda: [_calc(1), _calc(2, coulomb_sr_rc=4.2)], "external Coulomb short-range part"),
        (lambda: [_calc(1), _calc(2, coulomb_sr_envelope="cosine")], "external Coulomb short-range part"),
        (lambda: [_calc(1), _calc(2, **SR_EMBEDDED)], "external Coulomb short-range part"),  # subtract_sr
        (lambda: [_dispersion(1), _calc(2)], "DFT-D3 parameters"),
        *(
            (lambda key=key: [_dispersion(1), _dispersion(2, **{key: 0.37})], "DFT-D3 parameters")
            for key in ("s6", "s8", "a1", "a2")
        ),
    ],
)
def test_different_settings_raise(make, setting):
    models = make()
    if setting == "cutoff":  # a raw module's cutoff attribute sets the neighbor list
        models[1].cutoff = 4.5
    with pytest.raises(ValueError, match=rf"but .*{setting}.* is .* for member 0 .* for member 1"):
        AIMNet2EnsembleCalculator(models)


@pytest.mark.parametrize("key", ["s6", "s8", "a1", "a2"])
@pytest.mark.parametrize("float32_first", [False, True])
def test_float32_rounding_of_a_dispersion_parameter_is_ignored(key, float32_first):
    params = {**D3_PARAMS, "s6": 0.64}  # 1.0 has no rounding
    rounded = float(np.float32(params[key]))
    calcs = [_dispersion(1, **params), _dispersion(2, **{**params, key: rounded})]
    first, second = (getattr(calc.external_dftd3, key) for calc in calcs)
    assert 0 < abs(first - second) < 1e-6 * abs(first)
    AIMNet2EnsembleCalculator(calcs[::-1] if float32_first else calcs)
    calcs[1] = _dispersion(2, **{**params, key: params[key] * (1 + 1e-5)})
    with pytest.raises(ValueError, match="DFT-D3 parameters"):
        AIMNet2EnsembleCalculator(calcs)


@pytest.mark.parametrize("cutoffs", [(15, 15.000001), (15.000001, 15), (15, 15.0), (15.0, 15)])
def test_integer_and_float_settings_compare_in_both_orders(cutoffs):
    calcs = [_calc(1), _calc(2)]
    for calc, cutoff in zip(calcs, cutoffs, strict=True):
        calc.set_lr_cutoff(cutoff)
    AIMNet2EnsembleCalculator(calcs)
    calcs[1].set_lr_cutoff(cutoffs[1] + 0.001)
    with pytest.raises(ValueError, match="but coulomb_cutoff is"):
        AIMNet2EnsembleCalculator(calcs)


@pytest.mark.parametrize(
    ("change", "setting"),
    [
        (lambda calc: calc.set_lrcoulomb_method("dsf"), "coulomb_method"),
        (lambda calc: calc.set_lr_cutoff(9.0), "coulomb_cutoff"),
        (lambda calc: calc.set_dftd3_cutoff(9.0), "dftd3_cutoff"),
        (lambda calc: calc.set_dftd3_cutoff(15.0, 0.4), "DFT-D3 smoothing range"),
    ],
)
def test_changing_one_member_later_raises_on_the_next_call(change, setting):
    ensemble = AIMNet2EnsembleCalculator([_dispersion(1), _dispersion(2)])
    ensemble(_single(0))
    change(ensemble.calculators[1])
    with pytest.raises(ValueError, match=f"but {setting} is"):
        ensemble(_single(0))


@pytest.mark.parametrize(
    ("first", "second", "setting"),
    [
        ({"method": "dsf"}, {"method": "dsf", "dsf_alpha": 0.25}, "dsf_alpha"),
        ({"method": "dsf"}, {"method": "dsf", "cutoff": 12.0}, "coulomb_cutoff"),
        ({"method": "ewald"}, {"method": "ewald", "ewald_accuracy": 1e-4}, "ewald_accuracy"),
        ({"method": "pme"}, {"method": "pme", "ewald_accuracy": 1e-4}, "ewald_accuracy"),
    ],
)
def test_different_coulomb_parameters_raise(first, second, setting):
    calcs = [_calc(1), _calc(2)]
    for calc, options in zip(calcs, (first, second), strict=True):
        calc.set_lrcoulomb_method(**options)
    with pytest.raises(ValueError, match=f"but {setting} is"):
        AIMNet2EnsembleCalculator(calcs)


def _dsf_then_cutoff(calc):
    calc.set_lrcoulomb_method("dsf")
    calc.set_lr_cutoff(9.0)


def _cutoff_then_dsf(calc):
    calc.set_lr_cutoff(9.0)
    calc.set_lrcoulomb_method("dsf", cutoff=9.0)


def _other_dsf_radius(calc):
    _dsf_then_cutoff(calc)
    calc.external_coulomb.dsf_rc = 8.0  # only the radius in the energy; coulomb_cutoff stays 9


def _ewald_then_cutoff(calc):
    calc.set_lrcoulomb_method("ewald")
    calc.set_dftd3_cutoff(9.0)


def _cutoff_then_ewald(calc):
    calc.set_dftd3_cutoff(9.0)
    calc.set_lrcoulomb_method("ewald")


def _wider_smoothing(calc):
    calc.set_dftd3_cutoff(20.0, 0.4)  # starts at 12 Angstrom like the default, but ends at 20
    calc.set_lr_cutoff(15.0)


@pytest.mark.parametrize(
    ("first", "second", "setting"),
    [
        (_cutoff_then_dsf, _other_dsf_radius, "dsf_rc"),
        (_cutoff_then_ewald, _ewald_then_cutoff, "cutoff_lr"),
        (lambda calc: calc.set_lr_cutoff(15.0), _wider_smoothing, "DFT-D3 smoothing range"),
    ],
)
def test_setter_order_that_leaves_one_setting_different_raises(first, second, setting):
    calcs = [_dispersion(1), _dispersion(2)]
    ensemble = AIMNet2EnsembleCalculator(calcs)
    for calc, change in zip(calcs, (first, second), strict=True):
        change(calc)
    with pytest.raises(ValueError, match=f"but {setting} is"):
        ensemble(_single(0))
    with pytest.raises(ValueError, match=f"but {setting} is"):
        AIMNet2EnsembleCalculator(calcs)


def test_order_of_the_dsf_and_cutoff_setters_does_not_matter():
    calcs = [_dispersion(1), _dispersion(2)]
    _cutoff_then_dsf(calcs[0])
    _dsf_then_cutoff(calcs[1])
    AIMNet2EnsembleCalculator(calcs)(_single(0))


def test_unused_dsf_radius_may_differ():
    # The DSF values of an earlier method, or of the periodic switch, do not enter a "simple" evaluation.
    calcs = [_calc(1), _calc(2)]
    calcs[1].set_lrcoulomb_method("dsf", cutoff=9.0, dsf_alpha=0.3)
    calcs[1].set_lrcoulomb_method("simple")
    data = {**_single(0), "cell": torch.eye(3) * 12.0}
    out = AIMNet2EnsembleCalculator(calcs)(data)
    fresh = AIMNet2EnsembleCalculator([_calc(1), _calc(2)])(data)
    torch.testing.assert_close(out["energy_std"], fresh["energy_std"])


@pytest.mark.parametrize(
    ("name", "options", "change"),
    [
        *(
            ("LRCoulomb", {}, change)
            for change in (
                {"key_in": "charges_pre"},
                {"key_out": "e_h"},
                {"rc": 4.2},
                {"method": "dsf"},
                {"dsf_alpha": 0.25},
                {"dsf_rc": 12.0},
                {"ewald_accuracy": 1e-4},
                {"subtract_sr": False},
                {"envelope": "cosine"},
            )
        ),
        ("SRCoulomb", {}, {"envelope": "cosine"}),
        ("D3TS", {"a1": 0.5, "a2": 3.0, "s8": 0.4}, {"s8": 0.5}),
        *(("DFTD3", D3_PARAMS, {key: 0.37}) for key in ("s6", "s8", "a1", "a2")),
        ("DFTD3", D3_PARAMS, {"smoothing_fraction": 0.4}),
        ("DFTD3", D3_PARAMS, {"cutoff": 20.0, "smoothing_fraction": 0.4}),  # the same start of the smoothing
    ],
)
def test_each_setting_of_an_embedded_module_must_match(name, options, change):
    from aimnet.modules import lr

    keys = {} if name in ("DFTD3", "D3TS") else {"key_in": "charges"}
    calcs = []
    for seed, extra in ((1, {}), (2, change)):
        model = _model(seed, needs_coulomb=False)
        model.outputs["extra"] = getattr(lr, name)(**{**keys, "key_out": "energy", **options, **extra})
        calcs.append(AIMNet2Calculator(model, device="cpu"))
    with pytest.raises(ValueError, match="long-range modules inside the model"):
        AIMNet2EnsembleCalculator(calcs)


def test_embedded_long_range_modules_must_match():
    from aimnet.modules import LRCoulomb, SRCoulomb

    def calc(seed, module):
        model = _model(seed, needs_coulomb=False)
        model.outputs["extra"] = module
        return AIMNet2Calculator(model, device="cpu")

    def coulomb(**options):
        return LRCoulomb(key_in="charges", key_out="energy", **options)

    def short_range(rc):
        return SRCoulomb(rc=rc, key_in="charges", key_out="energy")

    for first, second in (
        (coulomb(method="simple"), coulomb(method="dsf")),
        (coulomb(method="dsf"), coulomb(method="dsf", dsf_rc=12.0)),
        (short_range(4.6), short_range(4.2)),
        (short_range(4.6), torch.nn.Identity()),
    ):
        with pytest.raises(ValueError, match="long-range modules inside the model"):
            AIMNet2EnsembleCalculator([calc(1, first), calc(2, second)])
    AIMNet2EnsembleCalculator([calc(1, short_range(4.6)), calc(2, short_range(4.599999904632568))])


def _calc_with_embedded_coulomb(seed: int) -> AIMNet2Calculator:
    """A calculator whose metadata does not declare the Coulomb module inside the model."""
    from aimnet.modules import LRCoulomb

    model = _model(seed, needs_coulomb=False)
    model.outputs["lrcoulomb"] = LRCoulomb(key_in="charges", key_out="energy")
    return AIMNet2Calculator(model, device="cpu")


def _method_then_cutoff(calc, method=None):
    if method is not None:
        calc.set_lrcoulomb_method(method)
    calc.set_lr_cutoff(9.0)


@pytest.mark.parametrize(
    ("make", "method", "change"),
    [
        *((lambda seed: _calc(seed, needs_coulomb=False), method, _method_then_cutoff) for method in ("simple", "dsf")),
        *(
            (lambda seed: _calc(seed, needs_coulomb=False), method, AIMNet2Calculator.set_lrcoulomb_method)
            for method in ("ewald", "pme")
        ),
    ],
)
def test_coulomb_method_without_external_coulomb_must_match(make, method, change):
    # The public coulomb_method is None here, but the method still switches a periodic input to DSF or requires a cell.
    calcs = [make(1), make(1)]
    ensemble = AIMNet2EnsembleCalculator(calcs)
    if change is _method_then_cutoff:
        change(calcs[0])
    change(calcs[1], method)
    assert [calc.coulomb_method for calc in calcs] == [None, None]
    message = rf"set_lrcoulomb_method\(\) is None for member 0 .* '{method}' for member 1 .*on the ensemble"
    with pytest.raises(ValueError, match=message):
        ensemble({**_single(0), "cell": torch.eye(3) * 4.0})
    with pytest.raises(ValueError, match=message):
        AIMNet2EnsembleCalculator(calcs)
    ensemble.set_lrcoulomb_method("simple")
    assert ensemble(_single(0))["energy_std"].item() == 0


def test_embedded_coulomb_setter_warns_and_keeps_embedded_method():
    calc = _calc_with_embedded_coulomb(1)
    assert calc._coulomb_method == "simple"
    with pytest.warns(UserWarning, match="embedded Coulomb module"):
        calc.set_lrcoulomb_method("dsf")
    assert calc._coulomb_method == "simple"


def test_embedded_settings_of_torchscript_modules_must_match():
    class LRCoulomb(torch.nn.Module):  # legacy TorchScript files keep the class name and scalar attributes
        def __init__(self, dsf_alpha: float):
            super().__init__()
            self.method = "dsf"
            self.dsf_alpha = dsf_alpha

        def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return data

    def calc(seed, dsf_alpha):
        model = _model(seed)
        model.outputs["extra"] = torch.jit.script(LRCoulomb(dsf_alpha))
        return AIMNet2Calculator(model, device="cpu")

    with pytest.raises(ValueError, match="long-range modules inside the model"):
        AIMNet2EnsembleCalculator([calc(1, 0.2), calc(2, 0.25)])
    AIMNet2EnsembleCalculator([calc(1, 0.2), calc(2, 0.2)])


def test_members_with_cuda_graph_replay_raise(monkeypatch):
    # Any object stands for the graph cache, which needs CUDA; no member is evaluated with it.
    calcs = [_calc(1), _calc(2)]
    ensemble = AIMNet2EnsembleCalculator(calcs)
    monkeypatch.setattr(calcs[1], "_cuda_graph", object())  # one member is enough
    message = r"CUDA-graph replay is not supported .* enabled for member 1 .*cuda_graph=False"
    with pytest.raises(ValueError, match=message):
        ensemble(_single(0))
    with pytest.raises(ValueError, match=message):
        AIMNet2EnsembleCalculator(calcs)


def test_cuda_graph_request_without_effect_is_accepted(monkeypatch):
    monkeypatch.setenv("AIMNET_CUDA_GRAPH", "1")  # read only with cuda_graph=None
    AIMNet2EnsembleCalculator([_model(1), _model(2)], device="cpu")
    with pytest.warns(UserWarning, match="CUDA-graph replay is not used"):
        ensemble = AIMNet2EnsembleCalculator([_model(1), _model(2)], device="cpu", cuda_graph=True)
    assert torch.isfinite(ensemble(_single(0))["energy_std"]).all()


# --- passthrough ----------------------------------------------------------------------------------------------------


def test_set_lrcoulomb_method_reaches_every_member():
    ensemble = AIMNet2EnsembleCalculator([_calc(1), _calc(2)])
    ensemble.set_lrcoulomb_method("dsf", cutoff=9.0, dsf_alpha=0.3)
    for calc in ensemble.calculators:
        assert (calc.coulomb_method, calc.coulomb_cutoff) == ("dsf", 9.0)
        assert (calc.external_coulomb.dsf_rc, calc.external_coulomb.dsf_alpha) == (9.0, 0.3)
    assert (ensemble.coulomb_method, ensemble.coulomb_cutoff, ensemble.cutoff_lr) == ("dsf", 9.0, 9.0)
    ensemble.set_lrcoulomb_method("ewald", ewald_accuracy=1e-4)
    assert [calc.external_coulomb.ewald_accuracy for calc in ensemble.calculators] == [1e-4, 1e-4]


def test_attributes_and_signatures_match_the_single_calculator(ensemble):
    calc = ensemble.calculators[0]
    assert isinstance(ensemble.calculators, tuple)
    with pytest.raises(AttributeError):
        ensemble.calculators = ()
    for name in (
        *("device", "is_nse", "cutoff", "cutoff_lr", "nb_threshold", "coulomb_method", "coulomb_cutoff"),
        *("dftd3_cutoff", "has_external_coulomb", "has_external_dftd3"),
        *("keys_in", "keys_in_optional", "keys_out", "atom_feature_keys", "implemented_species"),
    ):
        assert getattr(ensemble, name) == getattr(calc, name), name
    assert ensemble.implemented_species == tuple(SPECIES)
    assert dict(ensemble.metadata) == dict(calc.metadata)

    def parameters(cls, method):
        return [(p.name, p.kind, p.default) for p in inspect.signature(getattr(cls, method)).parameters.values()]

    for method in ("eval", "set_lrcoulomb_method"):
        assert parameters(AIMNet2EnsembleCalculator, method) == parameters(AIMNet2Calculator, method)


def test_species_validation_follows_the_single_calculator(ensemble):
    data = {**_single(0), "numbers": torch.tensor([9, 1, 1])}
    with pytest.raises(ValueError, match="implemented_species"):
        ensemble(data)
    assert torch.isfinite(ensemble(data, validate_species=False)["energy"]).all()


# --- ASE ------------------------------------------------------------------------------------------------------------

DISAGREEMENT = ("energy_std", "forces_std", "max_force_std")


def _ase_atoms(base_calc, index: int = 2, cell: float | None = None, **options):
    ase = pytest.importorskip("ase", reason="ASE not installed")
    from aimnet.calculators import AIMNet2ASE

    coord, numbers, charge = SYSTEMS[index]
    atoms = ase.Atoms(numbers=numbers, positions=coord, cell=[cell] * 3 if cell else None, pbc=cell is not None)
    atoms.calc = AIMNet2ASE(base_calc, charge=charge, **options)
    return atoms


def _ase_atoms_like(atoms):
    """A copy of ``atoms`` with a new calculator that has no results."""
    copy = atoms.copy()
    copy.calc = type(atoms.calc)(atoms.calc.base_calc, charge=atoms.calc.charge)
    return copy


def _ase_input(atoms, charge: float = 0.0, mult: float = 1.0) -> dict:
    """The input that AIMNet2ASE builds for ``atoms``."""
    coord = torch.tensor(atoms.positions, dtype=torch.float32)
    numbers = torch.tensor(atoms.numbers)
    if atoms.pbc.any():
        extra = {"cell": atoms.cell.array, "pbc": atoms.pbc}
        return {"coord": coord, "numbers": numbers, "charge": torch.tensor(charge), "mult": torch.tensor(mult), **extra}
    batch = {"coord": coord[None], "numbers": numbers[None]}
    return {**batch, "charge": torch.tensor([charge]), "mult": torch.tensor([mult])}


def _check_ase_disagreement(results, expected, n_atoms: int) -> None:
    assert type(results["energy_std"]) is type(results["max_force_std"]) is float
    assert results["energy_std"] == expected["energy_std"].item() > 0
    assert results["max_force_std"] == expected["max_force_std"].item() == results["forces_std"].max() > 0
    assert isinstance(results["forces_std"], np.ndarray)
    assert results["forces_std"].shape == (n_atoms,)
    np.testing.assert_array_equal(results["forces_std"], expected["forces_std"].reshape(-1))


@pytest.mark.ase
def test_ase_returns_the_ensemble_results(ensemble):
    atoms = _ase_atoms(ensemble)
    expected = ensemble(_ase_input(atoms), forces=True)
    assert atoms.get_potential_energy() == expected["energy"].item()
    np.testing.assert_array_equal(atoms.get_forces(), expected["forces"][0])
    np.testing.assert_array_equal(atoms.get_charges(), expected["charges"][0])
    # A component that is zero by symmetry comes out as 0 or as rounding noise (1e-19), so an absolute tolerance is needed.
    dipole = expected["charges"][0].numpy() @ atoms.positions
    np.testing.assert_allclose(atoms.get_dipole_moment(), dipole, rtol=1e-6, atol=1e-6)
    _check_ase_disagreement(atoms.calc.results, expected, 4)


@pytest.mark.ase
@pytest.mark.parametrize("name", ["energy", *DISAGREEMENT])
def test_ase_disagreement_is_complete_after_any_request(ensemble, name):
    atoms = _ase_atoms(ensemble)
    value = atoms.calc.get_property(name, atoms)
    _check_ase_disagreement(atoms.calc.results, ensemble(_ase_input(atoms), forces=True), 4)
    np.testing.assert_array_equal(value, atoms.calc.results[name])


@pytest.mark.ase
def test_ase_disagreement_follows_moved_atoms(ensemble):
    atoms = _ase_atoms(ensemble)
    atoms.get_forces()
    before = dict(atoms.calc.results)
    atoms.positions[1] += [0.0, 0.0, 0.1]
    atoms.get_potential_energy()
    expected = ensemble(_ase_input(atoms), forces=True)
    _check_ase_disagreement(atoms.calc.results, expected, 4)
    for name in DISAGREEMENT:
        assert not np.array_equal(atoms.calc.results[name], before[name]), name
    # Without get_property, which clears the results when atoms move.
    atoms.positions[1] -= [0.0, 0.0, 0.1]
    atoms.calc.calculate(atoms, ["energy"])
    for name in DISAGREEMENT:
        np.testing.assert_array_equal(atoms.calc.results[name], before[name])


@pytest.mark.ase
def test_ase_periodic_ensemble():
    ensemble = AIMNet2EnsembleCalculator([_calc(1), _calc(2)])
    atoms = _ase_atoms(ensemble, cell=9.0)
    expected = ensemble(_ase_input(atoms), forces=True, stress=True)
    np.testing.assert_allclose(atoms.get_stress(voigt=False), expected["stress"], atol=1e-7)
    np.testing.assert_allclose(atoms.get_forces(), expected["forces"], atol=1e-6)
    results = atoms.calc.results
    assert results["energy"] == pytest.approx(expected["energy"].item(), abs=1e-5)
    assert results["energy_std"] == pytest.approx(expected["energy_std"].item(), abs=1e-5)
    np.testing.assert_allclose(results["forces_std"], expected["forces_std"], atol=1e-6)
    assert results["max_force_std"] == results["forces_std"].max() > 0
    molecule = _ase_atoms(ensemble)
    assert molecule.get_potential_energy() != results["energy"]


def _ase_base(kind: str):
    if kind == "single":
        return _calc(1)
    channels = 2 if kind == "spin-polarized ensemble" else 1
    return AIMNet2EnsembleCalculator([_model(seed, channels=channels) for seed in (1, 2)], device="cpu")


@pytest.mark.ase
@pytest.mark.parametrize("cell", [None, 9.0])
@pytest.mark.parametrize("kind", ["single", "ensemble", "spin-polarized ensemble"])
def test_ase_exports_only_the_properties_ase_defines(kind, cell):
    atoms = _ase_atoms(_ase_base(kind), index=0, cell=cell)
    calc = atoms.calc
    atoms.get_forces()
    names = {"energy", "forces", "charges", "dipole"}
    if cell:
        atoms.get_stress()
        names.add("stress")
    exported = calc.export_properties()
    assert set(exported) == {*names, "natoms"}  # ASE adds natoms
    for name in names - {"stress"}:
        np.testing.assert_array_equal(exported[name], calc.results[name])
    if cell:
        assert calc.results["stress"].shape == (3, 3)
        np.testing.assert_allclose(exported["stress"], atoms.get_stress(), rtol=1e-6)
        assert atoms.get_properties(["stress"])["stress"].shape == (6,)
    assert atoms.get_properties(["energy"])["energy"] == calc.results["energy"]
    # The values that ASE does not define stay readable.
    np.testing.assert_array_equal(calc.results["dipole_moment"], calc.results["dipole"])
    extra = [] if kind == "single" else DISAGREEMENT
    extra = [*extra, "spin_charges"] if calc.base_calc.is_nse else extra
    for name in ["dipole_moment", *extra]:
        np.testing.assert_array_equal(calc.get_property(name, atoms), calc.results[name])


@pytest.mark.ase
def test_ase_dipole_follows_moved_atoms():
    atoms = _ase_atoms(_calc(1))
    atoms.get_potential_energy()
    atoms.positions[1] += [0.0, 0.0, 0.3]
    dipole = atoms.get_dipole_moment()  # first, so that nothing else recalculates the charges
    np.testing.assert_array_equal(dipole, _ase_atoms_like(atoms).get_dipole_moment())
    np.testing.assert_allclose(dipole, atoms.get_charges() @ atoms.positions, atol=1e-6)


@pytest.mark.ase
def test_ase_get_properties_drops_the_results_of_the_old_geometry():
    atoms = _ase_atoms(_calc(1))
    old = atoms.get_forces()
    atoms.calc.calculate(atoms, ["energy"], [])  # nothing changed, so the forces stay valid
    np.testing.assert_array_equal(atoms.calc.results["forces"], old)
    atoms.positions[1] += [0.0, 0.0, 0.3]
    assert "forces" not in atoms.get_properties(["energy"])
    np.testing.assert_array_equal(atoms.get_forces(), _ase_atoms_like(atoms).get_forces())
    assert not np.array_equal(atoms.get_forces(), old)


@pytest.mark.ase
@pytest.mark.parametrize("suffix", ["traj", "extxyz"])
@pytest.mark.parametrize("cell", [None, 9.0])
@pytest.mark.parametrize("kind", ["single", "ensemble"])
def test_ase_files_store_the_dipole(kind, cell, suffix, tmp_path):
    from ase.io import read, write

    atoms = _ase_atoms(_ase_base(kind), index=0, cell=cell)
    atoms.get_forces()
    if cell:
        atoms.get_stress()
    write(tmp_path / f"frame.{suffix}", atoms)
    frame = read(tmp_path / f"frame.{suffix}")
    assert frame.calc.results.keys() == {"energy", "forces", "charges", "dipole"} | ({"stress"} if cell else set())
    np.testing.assert_allclose(frame.get_dipole_moment(), atoms.get_dipole_moment(), atol=1e-7)
    np.testing.assert_allclose(frame.get_forces(), atoms.get_forces(), atol=1e-7)


@pytest.mark.ase
def test_ase_hessian_of_an_ensemble(ensemble):
    atoms = _ase_atoms(ensemble)
    members = [_ase_atoms(calc).calc.get_hessian(atoms) for calc in ensemble.calculators]
    hessian = atoms.calc.get_hessian(atoms)
    assert hessian.shape == (12, 12)
    np.testing.assert_allclose(hessian, np.mean(members, axis=0), atol=1e-4)


@pytest.mark.ase
def test_ase_spin_polarized_ensemble():
    ensemble = AIMNet2EnsembleCalculator([_model(1, channels=2), _model(2, channels=2)], device="cpu")
    atoms = _ase_atoms(ensemble, index=0)
    assert atoms.calc.implemented_properties[-4:] == ["spin_charges", *DISAGREEMENT]
    for charge, mult in ((0.0, 1.0), (1.0, 2.0)):
        atoms.info.update(charge=charge, mult=mult)
        expected = ensemble(_ase_input(atoms, charge, mult), forces=True)
        assert atoms.get_potential_energy() == expected["energy"].item()
        np.testing.assert_array_equal(atoms.calc.get_spin_charges(), expected["spin_charges"][0])
        _check_ase_disagreement(atoms.calc.results, expected, 3)


@pytest.mark.ase
def test_ase_species_check_uses_the_common_species():
    # The first member declares no species, so only the ensemble knows them.
    models = [_model(1), _model(2, implemented_species=[8, 7, 6, 1])]
    del models[0]._metadata
    ensemble = AIMNet2EnsembleCalculator(models, device="cpu", needs_coulomb=False, allow_unknown_family=True)
    atoms = _ase_atoms(ensemble)
    assert atoms.calc.implemented_species.tolist() == SPECIES
    atoms.numbers[0] = 9
    with pytest.raises(ValueError, match="species are not implemented"):
        atoms.calc.set_atoms(atoms)


@pytest.mark.ase
@pytest.mark.parametrize("cell", [None, 9.0])
def test_ase_single_calculator_has_no_disagreement(cell):
    calc = _calc(1)
    atoms = _ase_atoms(calc, cell=cell)
    expected = calc(_ase_input(atoms))
    assert atoms.get_potential_energy() == expected["energy"].item()
    assert atoms.calc.results.keys() == {"energy", "charges", "dipole", "dipole_moment"}
    expected = calc(_ase_input(atoms), forces=True)
    np.testing.assert_array_equal(atoms.get_forces(), expected["forces"].detach().reshape(-1, 3))
    np.testing.assert_array_equal(atoms.get_charges(), expected["charges"].detach().reshape(-1))
    assert atoms.calc.results.keys() == {"energy", "charges", "dipole", "dipole_moment", "forces"}
    assert atoms.calc.implemented_properties == type(atoms.calc).implemented_properties
    assert not set(DISAGREEMENT) & set(type(atoms.calc).implemented_properties)
    assert atoms.calc.implemented_species.tolist() == SPECIES


@pytest.mark.ase
@pytest.mark.parametrize("species", [SPECIES, []])
def test_ase_wrapper_without_implemented_species(species):
    calc = _calc(1, implemented_species=species)

    class Wrapper:  # only what AIMNet2ASE needs, and no access to other attributes
        model, device, is_nse, keys_in = calc.model, calc.device, calc.is_nse, calc.keys_in

        def __call__(self, *args, **kwargs):
            return calc(*args, **kwargs)

    wrapped, direct = _ase_atoms(Wrapper()), _ase_atoms(calc)
    assert wrapped.get_potential_energy() == direct.get_potential_energy()
    np.testing.assert_array_equal(wrapped.get_forces(), direct.get_forces())
    if not species:
        assert wrapped.calc.implemented_species is direct.calc.implemented_species is None
        return
    assert wrapped.calc.implemented_species.tolist() == direct.calc.implemented_species.tolist() == SPECIES
    wrapped.numbers[0] = 9
    with pytest.raises(ValueError, match="species are not implemented"):
        wrapped.calc.set_atoms(wrapped)


@pytest.mark.ase
def test_ase_string_still_means_one_model(loaded):
    pytest.importorskip("ase", reason="ASE not installed")
    from aimnet.calculators import AIMNet2ASE

    assert isinstance(AIMNet2ASE("aimnet2").base_calc, AIMNet2Calculator)
    assert loaded == ["aimnet2-wb97m-d3_0"]


# --- CUDA -----------------------------------------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_matches_cpu(ensemble):
    cuda = AIMNet2EnsembleCalculator([_model(seed) for seed in (1, 2, 3)], device="cuda")
    built = [AIMNet2Calculator(_model(seed), device=device) for seed, device in ((1, "cuda"), (2, "cuda:0"))]
    assert AIMNet2EnsembleCalculator(built).device == "cuda"
    with pytest.raises(ValueError, match=r"device is 'cuda:0' for member 0 .* 'cpu' for member 1"):
        AIMNet2EnsembleCalculator([built[0], _calc(2)])
    skipped = {**_flat(order=(0, 2), mol_idx=(0, 2)), "charge": torch.zeros(3)}
    layouts = [_single(2), _padded(), _flat(), skipped, {**_flat(), "cell": torch.eye(3) * 12.0}]
    for data in layouts:
        expected = ensemble(data, forces=True, stress="cell" in data)
        out = cuda(data, forces=True, stress="cell" in data)
        assert out.keys() == expected.keys()
        for key, value in out.items():
            assert value.device == torch.device("cuda:0"), key
            assert value.shape == expected[key].shape, key
            torch.testing.assert_close(value.cpu(), expected[key], atol=2e-5, rtol=1e-4)
    out = cuda(_flat(), forces=True, hessian=True)
    assert all(tensor.device.type == "cuda" for value in out.values() for tensor in value)


@pytest.mark.gpu
@pytest.mark.ase
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("cell", [None, 9.0])
def test_ase_ensemble_on_cuda_matches_cpu(cell):
    cpu, cuda = (
        _ase_atoms(AIMNet2EnsembleCalculator([_model(1), _model(2)], device=device), cell=cell)
        for device in ("cpu", "cuda")
    )
    for atoms in (cpu, cuda):
        atoms.get_forces()
    assert cuda.calc.results.keys() == cpu.calc.results.keys() >= set(DISAGREEMENT)
    for key, value in cpu.calc.results.items():
        np.testing.assert_allclose(cuda.calc.results[key], value, atol=2e-5, rtol=1e-4, err_msg=key)
    if cell is None:
        np.testing.assert_allclose(cuda.calc.get_hessian(cpu), cpu.calc.get_hessian(cpu), atol=1e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("path", ["keyword", "calculators", "one calculator", "environment"])
def test_cuda_graph_replay_on_cuda_raises(monkeypatch, path):
    # Construction only: evaluating several members with graphs can stop the process.
    # Replay supports these models only without the short-range part of the external Coulomb module.
    models, options = [_model(1, needs_coulomb=False), _model(2, needs_coulomb=False)], {"device": "cuda"}
    if path == "keyword":
        options["cuda_graph"] = True
    elif path == "environment":
        monkeypatch.setenv("AIMNET_CUDA_GRAPH", "1")
        options["cuda_graph"] = None
    else:
        graphs = (False, True) if path == "one calculator" else (True, True)
        models = [
            AIMNet2Calculator(model, device="cuda", cuda_graph=on) for model, on in zip(models, graphs, strict=True)
        ]
        assert [calc._cuda_graph is not None for calc in models] == list(graphs)
        options = {}
    with pytest.raises(ValueError, match=r"CUDA-graph replay is not supported .*cuda_graph=False"):
        AIMNet2EnsembleCalculator(models, **options)
    if path == "environment":  # the variable alone changes nothing
        del options["cuda_graph"]
        assert torch.isfinite(AIMNet2EnsembleCalculator(models, **options)(_single(0))["energy_std"]).all()


# --- released models ------------------------------------------------------------------------------------------------


@pytest.mark.network
def test_registry_family_loads_and_disagrees_slightly():
    ensemble = AIMNet2EnsembleCalculator("aimnet2", device="cpu")
    assert len(ensemble.calculators) == len(get_family_policy(FAMILY).members) == 4
    out = ensemble(_single(0), forces=True)
    energies = [calc(_single(0))["energy"].item() for calc in ensemble.calculators]
    assert out["energy"].item() == pytest.approx(sum(energies) / 4, abs=1e-6)
    assert 1e-5 < out["energy_std"].item() < 0.1
    assert 1e-5 < out["max_force_std"].item() < 0.5


@pytest.mark.network
def test_released_models_of_two_families_raise():
    with pytest.raises(ValueError, match="must belong to one family"):
        AIMNet2EnsembleCalculator(["aimnet2-wb97m-d3_0", "aimnet2-b973c-d3_0"], device="cpu")
    built = [AIMNet2Calculator(name, device="cpu") for name in ("aimnet2-b973c-d3_0", "aimnet2-b973c-2025-d3_0")]
    with pytest.raises(ValueError, match="must belong to one family"):
        AIMNet2EnsembleCalculator(built)


@pytest.mark.network
@pytest.mark.hf
def test_released_repo_matches_the_registry_family():
    repo = AIMNet2EnsembleCalculator("isayevlab/aimnet2-wb97m-d3", members=[0, 1], device="cpu")
    registry = AIMNet2EnsembleCalculator("aimnet2", members=[0, 1], device="cpu")
    for key, value in repo(_single(0), forces=True).items():
        torch.testing.assert_close(value, registry(_single(0), forces=True)[key], atol=1e-5, rtol=1e-5)
