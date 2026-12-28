"""``aimnet export`` run from a state dict to a loadable artifact, on small models."""

import click.testing
import pytest
import torch
from test_convert_legacy import (
    BASE,
    D3TS,
    DFTD3,
    DISP_PARAM,
    LRCOULOMB,
    WITH_LR,
    _config,
    _module,
    _output,
    _write_yaml,
)

from aimnet.calculators import AIMNet2Calculator
from aimnet.cli import cli
from aimnet.config import build_module
from aimnet.models.base import load_model


def _export(tmp_path, trained_outputs, yaml_outputs=None, *flags, edit=None):
    """Export the weights of a model with ``trained_outputs``; return the CLI result, output path and weights."""
    torch.manual_seed(7)
    weights = build_module(_config(trained_outputs)).state_dict()
    if edit is not None:
        edit(weights)
    torch.save(weights, tmp_path / "weights.pt")
    config = _write_yaml(tmp_path, trained_outputs if yaml_outputs is None else yaml_outputs)
    (tmp_path / "model.sae").write_text("1: -0.5\n6: -37.8\n")
    out = tmp_path / "exported.pt"
    args = [str(tmp_path / "weights.pt"), str(out), "--model", str(config), "--sae", str(tmp_path / "model.sae")]
    torch.manual_seed(11)  # other initial weights than the file has
    return click.testing.CliRunner().invoke(cli, ["export", *args, *flags]), out, weights


@pytest.mark.parametrize("name", ["dftd3", "d3bj", "disp"])
def test_export_moves_tabulated_dispersion_out_of_the_model(tmp_path, name):
    result, out, _ = _export(tmp_path, {**BASE, name: DFTD3})
    assert result.exit_code == 0, result.output
    model, metadata = load_model(str(out))
    assert metadata["needs_dispersion"] is True
    assert metadata["d3_params"] == {"s8": 0.25, "a1": 0.35, "a2": 4.5, "s6": 0.9}
    assert metadata["has_embedded_d3ts"] is False
    assert name not in dict(model.outputs.named_children())


@pytest.mark.parametrize("name", ["dftd3", "d3bj", "d3ts", "disp"])
def test_export_keeps_d3ts_in_the_model(tmp_path, name):
    result, out, _ = _export(tmp_path, {**BASE, name: D3TS})
    assert result.exit_code == 0, result.output
    model, metadata = load_model(str(out))
    assert metadata["needs_dispersion"] is False
    assert metadata["d3_params"] is None
    assert metadata["has_embedded_d3ts"] is True
    assert metadata["has_embedded_lr"] is True
    assert name in dict(model.outputs.named_children())
    calc = AIMNet2Calculator(str(out), device="cpu")
    assert calc.lr
    assert calc.cutoff_lr == 15.0


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"dftd3": DFTD3}, {"d3bj": D3TS}),
        ({"dftd3": D3TS}, {"d3bj": DFTD3}),
        ({"d3bj": DFTD3}, {"d3ts": D3TS}),
        ({"dftd3": DFTD3}, {"disp": D3TS}),
    ],
)
def test_export_refuses_tabulated_and_learned_dispersion_together(tmp_path, first, second):
    result, out, _ = _export(tmp_path, {**BASE, **first, **second})
    assert result.exit_code != 0
    assert "leads to double dispersion correction" in str(result.exception)
    assert not out.exists()


def _assert_refused(result, out, *texts):
    assert result.exit_code != 0
    for text in texts:
        assert text in result.output or text in str(result.exception)
    assert not out.exists()


def test_export_writes_exactly_the_trained_weights(tmp_path):
    result, out, weights = _export(tmp_path, {**WITH_LR, "dipole": _module("Dipole")})
    assert result.exit_code == 0, result.output
    saved = torch.load(out, weights_only=True)["state_dict"]
    removed = ("outputs.lrcoulomb.", "outputs.dftd3.")
    expected = {k: v for k, v in weights.items() if not k.startswith(removed)}
    assert set(saved) == set(expected) | {"outputs.srcoulomb.rc"}
    # These two are changed on purpose: baked-in SAE and masked species.
    for key in set(expected) - {"outputs.atomic_shift.shifts.weight", "afv.weight"}:
        assert torch.equal(saved[key], expected[key]), key
    load_model(str(out))


def test_export_fails_on_missing_weights(tmp_path):
    result, out, _ = _export(tmp_path, BASE, edit=lambda weights: weights.pop("mlps.0.0.weight"))
    _assert_refused(result, out, "Missing from the weights file: ['mlps.0.0.weight']")


def test_export_fails_on_leftover_weights(tmp_path):
    result, out, _ = _export(tmp_path, {**BASE, "extra": _output("extra")}, BASE)
    _assert_refused(result, out, "Not in the model: ['outputs.extra.mlp.0.weight'")


def _resize_a_weight(weights):
    weights["mlps.0.0.weight"] = weights["mlps.0.0.weight"][:, :-1]


@pytest.mark.parametrize(
    ("edit", "text"),
    [
        (lambda weights: weights.pop("mlps.0.0.weight"), "Missing from the weights file: ['mlps.0.0.weight']"),
        (_resize_a_weight, "size mismatch for mlps.0.0.weight"),
    ],
    ids=["missing", "resized"],
)
def test_export_command_reports_a_mismatch_without_a_traceback(tmp_path, edit, text):
    result, out, _ = _export(tmp_path, BASE, edit=edit)
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # any other exception reaches the user as a traceback
    assert result.output.count("Error: The weights in") == 1
    assert text in result.output
    assert not out.exists()


def test_failed_export_keeps_an_existing_output_file(tmp_path):
    (tmp_path / "exported.pt").write_bytes(b"original artifact")
    result, out, _ = _export(tmp_path, BASE, edit=lambda weights: weights.pop("mlps.0.0.weight"))
    assert result.exit_code != 0
    assert out.read_bytes() == b"original artifact"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml", "exported.pt", "model.sae", "weights.pt"]


def test_export_function_raises(tmp_path):
    from aimnet.train.export_model import export_model

    _, out, _ = _export(tmp_path, {**BASE, "extra": _output("extra")}, BASE)
    paths = [str(tmp_path / name) for name in ("weights.pt", "exported.pt", "config.yaml", "model.sae")]
    with pytest.raises(RuntimeError, match="do not match the model built from the YAML"):
        export_model.callback(*paths, None, None)
    assert not out.exists()


@pytest.mark.parametrize(
    ("trained", "yaml_outputs"),
    [
        # The Coulomb cutoff is read from the weights if the YAML does not list LRCoulomb.
        ({"lrcoulomb": LRCOULOMB}, {}),
        # Heads whose only state is a constant table of masses.
        ({}, {"dipole": _module("Dipole"), "quadrupole": _module("Quadrupole")}),
        ({"dipole": _module("Dipole"), "quadrupole": _module("Quadrupole")}, {}),
    ],
    ids=["lrcoulomb_omitted", "heads_added", "heads_omitted"],
)
def test_export_tolerates_differences_without_weights(tmp_path, trained, yaml_outputs):
    result, out, _ = _export(tmp_path, {**BASE, **trained}, {**BASE, **yaml_outputs})
    assert result.exit_code == 0, result.output
    model, metadata = load_model(str(out))
    assert metadata["needs_coulomb"] is ("lrcoulomb" in trained)
    if yaml_outputs:
        assert model.outputs.dipole.mass[6].item() == pytest.approx(12.011, abs=0.01)


def test_export_needs_disp_param0_from_the_weights_or_the_ptfile(tmp_path):
    outputs = {**BASE, "c6_alpha": DISP_PARAM}

    def drop(weights):
        del weights["outputs.c6_alpha.disp_param0"]

    without_reference = {**BASE, "c6_alpha": {"class": "aimnet.modules.lr.DispParam"}}
    result, out, _ = _export(tmp_path, outputs, without_reference, edit=drop)
    _assert_refused(result, out, "['outputs.c6_alpha.disp_param0']")

    reference = torch.rand(64, 2)
    torch.save(reference, tmp_path / "ref.pt")
    with_ptfile = {
        **BASE,
        "c6_alpha": {"class": "aimnet.modules.lr.DispParam", "kwargs": {"ptfile": str(tmp_path / "ref.pt")}},
    }
    result, out, _ = _export(tmp_path, outputs, with_ptfile, edit=drop)
    assert result.exit_code == 0, result.output
    assert torch.equal(torch.load(out, weights_only=True)["state_dict"]["outputs.c6_alpha.disp_param0"], reference)


def test_export_does_not_drop_dispersion_that_the_yaml_omits(tmp_path):
    result, out, _ = _export(tmp_path, {**BASE, "dftd3": DFTD3}, BASE)
    _assert_refused(result, out, "tabulated DFT-D3 dispersion that the model YAML does not list: ['dftd3']")

    result, out, _ = _export(tmp_path, {**BASE, "dftd3": DFTD3}, BASE, "--no-dispersion")
    assert result.exit_code == 0, result.output
    assert torch.load(out, weights_only=True)["needs_dispersion"] is False


@pytest.mark.parametrize("yaml_outputs", [{}, {"d3bj": DFTD3}], ids=["omitted", "as_tabulated"])
def test_export_does_not_drop_a_d3ts_called_d3bj(tmp_path, yaml_outputs):
    result, out, _ = _export(tmp_path, {**BASE, "d3bj": D3TS}, {**BASE, **yaml_outputs})
    _assert_refused(result, out, "Not in the model: ['outputs.d3bj.r4r2']")


@pytest.mark.parametrize("cell", [None, 24.0], ids=["open", "periodic"])
@pytest.mark.parametrize("coulomb", [{"lrcoulomb": LRCOULOMB}, {}], ids=["coulomb", "no_coulomb"])
def test_undeclared_d3ts_is_evaluated_like_a_declared_one(tmp_path, coulomb, cell):
    """Earlier exports did not declare a D3TS under a name other than those reserved for dispersion."""
    disp_mlp = _output("disp_param")
    disp_mlp["kwargs"]["n_out"] = 2
    reference = {"ref_c6": {1: 2.0, 6: 30.0}, "ref_alpha": {1: 4.0, 6: 12.0}}
    trained = {
        **BASE,
        "disp_mlp": disp_mlp,
        "c6_alpha": {"class": "aimnet.modules.lr.DispParam", "kwargs": reference},
        "disp": D3TS,
        **coulomb,
    }
    result, declared, _ = _export(tmp_path, trained)
    assert result.exit_code == 0, result.output
    artifact = torch.load(declared, weights_only=True)
    assert artifact["has_embedded_d3ts"] is True
    undeclared = tmp_path / "undeclared.pt"
    # Without Coulomb, the earlier exporters recorded no embedded long-range module at all.
    torch.save({**artifact, "has_embedded_d3ts": False, "has_embedded_lr": bool(coulomb)}, undeclared)

    # Two fragments 11 A apart: inside the 15 A dispersion list, beyond the Ewald real-space list.
    fragment = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-0.4, 1.0, 0.0]]) + 1.0
    data = {"coord": torch.cat([fragment, fragment + torch.tensor([11.0, 0.0, 0.0])]), "numbers": [6, 1, 1] * 2}
    data["charge"] = 0.0
    if cell is not None:
        data["cell"] = cell * torch.eye(3)
    energies = []
    for path in (declared, undeclared):
        calc = AIMNet2Calculator(str(path), device="cpu")
        assert calc.lr
        assert calc.cutoff_lr == (float("inf") if coulomb else 15.0)
        if cell is not None and coulomb:
            calc.set_lrcoulomb_method("ewald")
        energies.append(calc(dict(data))["energy"].item())
    assert energies[1] == pytest.approx(energies[0], rel=0, abs=1e-9)


@pytest.mark.parametrize("name", ["d3bj", "disp"])
def test_calculator_of_a_raw_model_builds_a_list_for_d3ts(name):
    calc = AIMNet2Calculator(build_module(_config({**BASE, name: D3TS})), device="cpu")
    assert calc.lr
    assert calc.cutoff_lr == 15.0
