"""``aimnet export`` run from a state dict to a loadable artifact, on small models."""

import click.testing
import pytest
import torch
from test_convert_legacy import BASE, D3TS, DFTD3, _config, _write_yaml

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
