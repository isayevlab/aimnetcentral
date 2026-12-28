"""Conversion of legacy TorchScript archives with ``load_v1_model``.

The archives are made here: a small model is built from a YAML config with the
real ``build_module``, and its state dict and output settings are copied into a
scriptable module tree that has the class names and layout of a legacy ``.jpt``.
The current ``AIMNet2`` cannot be scripted itself, and conversion only reads the
state dict, class names and attributes of an archive.
"""

import copy
import warnings
from pathlib import Path

import click.testing
import pytest
import torch
import yaml
from torch import Tensor, nn

from aimnet.config import build_module
from aimnet.models.base import load_model
from aimnet.models.utils import extract_d3_params, load_v1_model, validate_state_dict_keys


def _output(key_out="energy", **mlp):
    return {
        "class": "aimnet.modules.Output",
        "kwargs": {
            "n_in": 8,
            "n_out": 1,
            "key_in": "aim",
            "key_out": key_out,
            # Two hidden layers, because MLP() then uses one activation instance twice.
            "mlp": {"activation_fn": "torch.nn.GELU", "last_linear": True, "hidden": [4, 4], **mlp},
        },
    }


def _module(name, **kwargs):
    return {"class": f"aimnet.modules.{name}", "kwargs": kwargs}


SHIFT = _module("AtomicShift", key_in="energy", key_out="energy")
SUM = _module("AtomicSum", key_in="energy", key_out="energy")
SRREP = _module("SRRep", key_out="energy", cutoff_fn="exp_cutoff", rc=2.2, reduce_sum=True)
LRCOULOMB = _module("LRCoulomb", rc=4.1, key_in="charges", key_out="energy")
DFTD3 = _module("DFTD3", s8=0.25, a1=0.35, a2=4.5, s6=0.9)
DISP_PARAM = {"class": "aimnet.modules.lr.DispParam", "kwargs": {"ref_c6": {1: 2.0, 6: 3.0}, "ref_alpha": {1: 4.0}}}
D3TS = _module("D3TS", a1=0.75, a2=2.7, s8=0.8, key_in="disp_param", key_out="energy")

BASE = {"energy_mlp": _output(), "atomic_shift": SHIFT, "atomic_sum": SUM}
# Long-range modules sit before weighted outputs, so positions differ between
# the full YAML and the one they have been stripped from.
WITH_LR = {
    "energy_mlp": _output(),
    "lrcoulomb": LRCOULOMB,
    "atomic_shift": SHIFT,
    "dftd3": DFTD3,
    "extra_mlp": _output("extra"),
    "atomic_sum": SUM,
    "srrep": SRREP,
}


def _config(outputs):
    config = {
        "class": "aimnet.models.AIMNet2",
        "kwargs": {
            "nfeature": 4,
            "d2features": True,
            "ncomb_v": 2,
            "hidden": [[8], [8], [8]],
            "aim_size": 8,
            "aev": {"rc_s": 5.0, "nshifts_s": 4},
            "outputs": outputs,
        },
    }
    return copy.deepcopy(config)


def _with_kwargs(spec, **kwargs):
    return {**spec, "kwargs": {**spec["kwargs"], **kwargs}}


def _renamed(outputs, old, new):
    return {(new if name == old else name): spec for name, spec in outputs.items()}


class _Node(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


def _mirror(module: nn.Module, class_name: str | None = None, hidden=()) -> nn.Module:
    """Copy the state and scalar attributes, except ``hidden``, of ``module`` into a scriptable tree."""
    node = type(class_name or type(module).__name__, (_Node,), {})()
    for name, value in vars(module).items():
        if name.startswith("_") or name == "training" or name in hidden:
            continue
        if isinstance(value, (bool, int, float, str)):
            setattr(node, name, value)
    for name, tensor in [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)]:
        node.register_buffer(name, tensor.detach().clone())
    for name, child in module._modules.items():  # named_children() skips repeated instances
        node.add_module(name, _mirror(child))
    return node


SPECIES = [1, 6]


def _write_archive(
    tmp_path,
    outputs,
    *,
    indexed,
    class_names=None,
    hidden=None,
    parameters=None,
    edit=None,
    listed_species=SPECIES,
):
    """Write a legacy archive for ``outputs``; return its path and its weights by output name.

    ``class_names``, ``hidden`` and ``parameters`` give, by output name, the
    class name to record, the attributes to leave out, and the tensors to store
    as parameters instead of buffers.
    """
    torch.manual_seed(7)
    model = build_module(_config(outputs))
    with torch.no_grad():  # rows of species that a model does not support are NaN
        model.afv.weight[[z for z in range(1, len(model.afv.weight)) if z not in SPECIES]] = float("nan")
    if edit is not None:
        edit(model)
    root = _mirror(model)
    class_names, hidden = class_names or {}, hidden or {}
    children = {
        name: _mirror(child, class_names.get(name), hidden.get(name, ()))
        for name, child in model.get_submodule("outputs").named_children()
    }
    for name, tensors in (parameters or {}).items():
        for tensor in tensors:
            value = children[name]._buffers.pop(tensor)
            children[name].register_parameter(tensor, nn.Parameter(value, requires_grad=False))
    root.outputs = nn.ModuleList(children.values()) if indexed else nn.ModuleDict(children)
    root.cutoff = 5.0
    root.register_buffer("impemented_species", torch.tensor(listed_species))
    path = tmp_path / "legacy.jpt"
    torch.jit.script(root).save(str(path))
    return path, {key: value.clone() for key, value in model.state_dict().items()}


def _write_yaml(tmp_path, outputs):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_config(outputs), sort_keys=False))
    return path


def _convert(tmp_path, archive, yaml_outputs, **kwargs):
    out = tmp_path / "converted.pt"
    torch.manual_seed(11)  # other initial weights than the archive has
    model, metadata = load_v1_model(
        str(archive), str(_write_yaml(tmp_path, yaml_outputs)), str(out), verbose=False, **kwargs
    )
    return model, metadata, out


def _unchecked_settings(caught):
    """Settings named in the "could not be checked" warnings among ``caught``."""
    texts = [str(w.message) for w in caught if "could not be checked" in str(w.message)]
    return [name for text in texts for name in text.rsplit(": ", 1)[1].split(", ")]


def _assert_weights(out: Path, expected: dict[str, Tensor], *, added=()):
    """The saved state dict holds exactly the archive's weights plus the ``added`` keys."""
    saved = torch.load(out, weights_only=True)["state_dict"]
    assert set(saved) == set(expected) | set(added)
    for key, value in expected.items():
        value = value.to(saved[key].dtype)
        assert torch.allclose(saved[key], value, rtol=0, atol=0, equal_nan=True), key


def _without_lr(state_dict):
    return {k: v for k, v in state_dict.items() if not k.startswith(("outputs.lrcoulomb.", "outputs.dftd3."))}


def test_indexed_archive_converts_with_exact_weights_and_archive_lr_parameters(tmp_path):
    archive, weights = _write_archive(tmp_path, WITH_LR, indexed=True)
    names = [name for name, _ in torch.jit.load(str(archive)).outputs.named_children()]
    assert names == [str(i) for i in range(len(WITH_LR))]
    # The YAML's long-range parameters are not the archive's.
    outputs = {
        **WITH_LR,
        "lrcoulomb": _with_kwargs(LRCOULOMB, rc=4.6),
        "dftd3": _with_kwargs(DFTD3, s8=0.39, a1=0.57, a2=3.1, s6=1.0),
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, metadata, out = _convert(tmp_path, archive, outputs)

    assert _unchecked_settings(caught) == []
    assert metadata["cutoff"] == 5.0
    assert metadata["implemented_species"] == SPECIES
    _assert_weights(out, _without_lr(weights), added=["outputs.srcoulomb.rc"])
    assert metadata["needs_coulomb"] is True
    assert metadata["coulomb_mode"] == "sr_embedded"
    assert metadata["coulomb_sr_rc"] == pytest.approx(4.1)
    assert model.outputs.srcoulomb.rc.item() == pytest.approx(4.1)
    assert metadata["needs_dispersion"] is True
    assert metadata["d3_params"] == pytest.approx({"s8": 0.25, "a1": 0.35, "a2": 4.5, "s6": 0.9})
    load_model(str(out))


def test_indexed_archive_without_lr_modules_needs_no_external_terms(tmp_path):
    outputs = {**BASE, "srrep": SRREP}
    archive, weights = _write_archive(tmp_path, outputs, indexed=True)
    _, metadata, out = _convert(tmp_path, archive, outputs)
    _assert_weights(out, weights)
    assert metadata["needs_coulomb"] is False
    assert metadata["needs_dispersion"] is False


def test_indexed_d3bj_class_is_accepted_as_dftd3(tmp_path):
    archive, _ = _write_archive(tmp_path, {**BASE, "dftd3": DFTD3}, indexed=True, class_names={"dftd3": "D3BJ"})
    yaml_outputs = {**BASE, "d3bj": _with_kwargs(DFTD3, s8=0.39)}
    _, metadata, _ = _convert(tmp_path, archive, yaml_outputs)
    assert metadata["needs_dispersion"] is True
    assert metadata["d3_params"]["s8"] == pytest.approx(0.25)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("name", ["dftd3", "d3bj", "d3ts"])
def test_d3ts_stays_embedded(tmp_path, name, indexed):
    outputs = {**BASE, "disp_mlp": {**_output("disp_param")}, "c6_alpha": DISP_PARAM, name: D3TS}
    archive, weights = _write_archive(tmp_path, outputs, indexed=indexed)
    yaml_outputs = {**outputs, "c6_alpha": {"class": "aimnet.modules.lr.DispParam"}}
    _, metadata, out = _convert(tmp_path, archive, yaml_outputs)
    _assert_weights(out, weights)
    assert metadata["needs_dispersion"] is False
    assert metadata["d3_params"] is None
    assert metadata["has_embedded_d3ts"] is True
    assert metadata["has_embedded_lr"] is True
    model, _ = load_model(str(out))
    assert type(model.outputs.get_submodule(name)).__name__ == "D3TS"


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("name", ["dftd3", "d3bj"])
def test_tabulated_dispersion_is_externalized(tmp_path, name, indexed):
    outputs = {**BASE, name: DFTD3}
    archive, weights = _write_archive(tmp_path, outputs, indexed=indexed)
    _, metadata, out = _convert(tmp_path, archive, outputs)
    _assert_weights(out, {k: v for k, v in weights.items() if not k.startswith(f"outputs.{name}.")})
    assert metadata["needs_dispersion"] is True
    assert metadata["d3_params"] == pytest.approx({"s8": 0.25, "a1": 0.35, "a2": 4.5, "s6": 0.9})
    assert metadata["has_embedded_d3ts"] is False
    load_model(str(out))


def test_dispersion_kind_does_not_depend_on_the_output_name(tmp_path):
    # Only an archive with named outputs can use names outside the reserved ones.
    archive, _ = _write_archive(tmp_path, {**BASE, "disp": DFTD3}, indexed=False)
    _, metadata, out = _convert(tmp_path, archive, {**BASE, "disp": DFTD3})
    assert (metadata["needs_dispersion"], metadata["has_embedded_d3ts"]) == (True, False)
    assert not any(k.startswith("outputs.disp.") for k in torch.load(out, weights_only=True)["state_dict"])

    archive, _ = _write_archive(tmp_path, {**BASE, "disp": D3TS}, indexed=False)
    _, metadata, out = _convert(tmp_path, archive, {**BASE, "disp": D3TS})
    assert (metadata["needs_dispersion"], metadata["has_embedded_d3ts"]) == (False, True)
    load_model(str(out))


@pytest.mark.parametrize(
    ("archive_outputs", "yaml_outputs", "error", "match"),
    [
        ({"d3bj": D3TS}, {"d3bj": DFTD3}, ValueError, "'d3bj' is a learned dispersion module in the model"),
        ({"d3bj": DFTD3}, {"d3bj": D3TS}, ValueError, "'d3bj' is a tabulated dispersion module in the model"),
        # The parameters of D3TS must not be recorded as those of a tabulated DFT-D3.
        ({"d3bj": D3TS}, {}, RuntimeError, r"Not in the model: \['outputs.d3bj.r4r2'\]"),
        ({"dftd3": DFTD3, "d3bj": D3TS}, {}, ValueError, "leads to double dispersion correction"),
    ],
    ids=["learned_as_tabulated", "tabulated_as_learned", "learned_omitted", "both_omitted"],
)
def test_named_archive_and_yaml_must_agree_on_dispersion(tmp_path, archive_outputs, yaml_outputs, error, match):
    archive, _ = _write_archive(tmp_path, {**BASE, **archive_outputs}, indexed=False)
    with pytest.raises(error, match=match):
        _convert(tmp_path, archive, {**BASE, **yaml_outputs})
    assert not (tmp_path / "converted.pt").exists()


# Archives exist in which the class D3BJ is the learned module, with `r4r2` as a
# parameter, and others in which it is the tabulated one, with all tables as parameters.
@pytest.mark.parametrize("stored_as", ["buffers", "parameters"])
@pytest.mark.parametrize(
    ("yaml_class", "error", "match"),
    [
        ("D3TS", None, None),
        ("D3BJ", ValueError, "'d3bj' is a learned dispersion module in the model but a tabulated one in the YAML"),
        ("DFTD3", ValueError, "'d3bj' is a learned dispersion module in the model but a tabulated one in the YAML"),
        (None, RuntimeError, r"Not in the model: \['outputs.d3bj.r4r2'\]"),
    ],
)
def test_learned_module_of_class_d3bj(tmp_path, stored_as, yaml_class, error, match):
    parameters = {"d3bj": ["r4r2"]} if stored_as == "parameters" else None
    archive, _ = _write_archive(
        tmp_path, {**BASE, "d3bj": D3TS}, indexed=False, class_names={"d3bj": "D3BJ"}, parameters=parameters
    )
    module = torch.jit.load(str(archive)).outputs.d3bj
    assert module.original_name == "D3BJ"
    assert [name for name, _ in getattr(module, f"named_{stored_as}")()] == ["r4r2"]
    assert extract_d3_params(torch.jit.load(str(archive))) is None

    yaml_outputs = dict(BASE)
    if yaml_class is not None:
        yaml_outputs["d3bj"] = {**D3TS, "class": f"aimnet.modules.{yaml_class}"}
    if error is None:
        _, metadata, _ = _convert(tmp_path, archive, yaml_outputs)
        assert (metadata["needs_dispersion"], metadata["d3_params"]) == (False, None)
        assert metadata["has_embedded_d3ts"] is True
    else:
        with pytest.raises(error, match=match):
            _convert(tmp_path, archive, yaml_outputs)
        assert not (tmp_path / "converted.pt").exists()


@pytest.mark.parametrize("stored_as", ["buffers", "parameters"])
def test_unnamed_learned_module_of_class_d3bj(tmp_path, stored_as):
    parameters = {"d3bj": ["r4r2"]} if stored_as == "parameters" else None
    outputs = {**BASE, "d3bj": D3TS}
    archive, _ = _write_archive(tmp_path, outputs, indexed=True, class_names={"d3bj": "D3BJ"}, parameters=parameters)
    _, metadata, _ = _convert(tmp_path, archive, outputs)
    assert (metadata["needs_dispersion"], metadata["d3_params"]) == (False, None)
    assert metadata["has_embedded_d3ts"] is True

    with pytest.raises(ValueError, match="class is D3TS in the archive but DFTD3 in the YAML"):
        _convert(tmp_path, archive, {**BASE, "d3bj": {**D3TS, "class": "aimnet.modules.D3BJ"}})


@pytest.mark.parametrize("stored_as", ["buffers", "parameters"])
@pytest.mark.parametrize("yaml_outputs", [BASE, {**BASE, "d3bj": DFTD3}], ids=["omitted", "listed"])
def test_tabulated_module_of_class_d3bj(tmp_path, stored_as, yaml_outputs):
    parameters = {"d3bj": ["rcov", "r4r2", "c6ab", "cn_ref"]} if stored_as == "parameters" else None
    archive, _ = _write_archive(
        tmp_path, {**BASE, "d3bj": DFTD3}, indexed=False, class_names={"d3bj": "D3BJ"}, parameters=parameters
    )
    _, metadata, _ = _convert(tmp_path, archive, yaml_outputs)
    assert metadata["needs_dispersion"] is True
    assert metadata["d3_params"]["s8"] == pytest.approx(0.25)


def test_indexed_atomic_shift_keeps_float64_under_any_name(tmp_path):
    outputs = {"energy_mlp": _output(), "shift": SHIFT, "atomic_sum": SUM}

    def edit(model):
        model.outputs.shift.double()
        with torch.no_grad():
            model.outputs.shift.shifts.weight.fill_(-1234.123456789)

    archive, weights = _write_archive(tmp_path, outputs, indexed=True, edit=edit)
    _, _, out = _convert(tmp_path, archive, outputs)
    saved = torch.load(out, weights_only=True)["state_dict"]
    assert torch.equal(saved["outputs.shift.shifts.weight"], weights["outputs.shift.shifts.weight"])


TWO_HEADS = {"first": _output("energy"), "second": _output("extra"), "atomic_sum": SUM}

INDEXED_MISMATCHES = {
    # The AQuaRef archive with the shipped aimnet2.yaml: SRRep on the Coulomb slot.
    "class": (
        {**BASE, "srrep": SRREP},
        {**BASE, "lrcoulomb": LRCOULOMB},
        r"output 3 .*'lrcoulomb'.*SRRep in the archive but LRCoulomb in the YAML",
    ),
    "lr_modules_swapped": (
        {**BASE, "lrcoulomb": LRCOULOMB, "dftd3": DFTD3},
        {**BASE, "dftd3": DFTD3, "lrcoulomb": LRCOULOMB},
        r"output 3 .*LRCoulomb in the archive but DFTD3",
    ),
    "d3ts_is_not_dftd3": ({**BASE, "d3bj": D3TS}, {**BASE, "d3bj": DFTD3}, r"D3TS in the archive but DFTD3"),
    "fewer_in_yaml": ({**BASE, "srrep": SRREP}, BASE, r"4 unnamed outputs .*SRRep.* YAML has 3"),
    "more_in_yaml": (BASE, {**BASE, "dipole": _module("Dipole")}, r"3 unnamed outputs .* YAML has 4"),
    "same_shape_heads_swapped": (
        TWO_HEADS,
        {"second": TWO_HEADS["second"], "first": TWO_HEADS["first"], "atomic_sum": SUM},
        r"output 0 .*key_out is 'energy' in the archive but 'extra'",
    ),
    "key_in": (
        {**BASE, "dipole": _module("Dipole", key_in="charges")},
        {**BASE, "dipole": _module("Dipole", key_in="other")},
        r"key_in is 'charges' in the archive but 'other'",
    ),
    "key_in_of_stripped_module": (
        {**BASE, "lrcoulomb": LRCOULOMB},
        {**BASE, "lrcoulomb": _with_kwargs(LRCOULOMB, key_in="other")},
        r"output 3 .*key_in is 'charges' in the archive but 'other'",
    ),
    "similar_class_name": (
        {**BASE, "srcoulomb": _module("SRCoulomb", rc=4.1)},
        {**BASE, "lrcoulomb": LRCOULOMB},
        r"class is SRCoulomb in the archive but LRCoulomb in the YAML",
    ),
    # Names that the converter acts on must hold the class they stand for.
    "srcoulomb_name_for_other_class": (
        {**BASE, "srrep": SRREP},
        {**BASE, "srcoulomb": SRREP},
        r"reserved for SRCoulomb, not SRRep",
    ),
    "d3ts_name_for_tabulated_class": (
        {**BASE, "dftd3": DFTD3},
        {**BASE, "d3ts": DFTD3},
        r"reserved for D3TS, not DFTD3",
    ),
    "lr_name_for_other_class": (
        {**BASE, "srrep": SRREP},
        {**BASE, "lrcoulomb": SRREP},
        r"reserved for LRCoulomb, not SRRep",
    ),
    "lr_class_under_other_name": (
        {**BASE, "lrcoulomb": LRCOULOMB},
        {**BASE, "coulomb": LRCOULOMB},
        r"LRCoulomb must be named lrcoulomb",
    ),
    # Settings that are not in the state dict.
    "cutoff_fn": (
        {**BASE, "srrep": SRREP},
        {**BASE, "srrep": _with_kwargs(SRREP, cutoff_fn="none")},
        r"outputs\.srrep\.cutoff_fn is 'exp_cutoff' in the archive but 'none'",
    ),
    "reduce_sum": (
        {**BASE, "srrep": SRREP},
        {**BASE, "srrep": _with_kwargs(SRREP, reduce_sum=False)},
        r"outputs\.srrep\.reduce_sum is True in the archive but False",
    ),
    "default_key_out": (
        {**BASE, "srrep": SRREP},
        {**BASE, "srrep": _module("SRRep", cutoff_fn="exp_cutoff", rc=2.2)},
        r"outputs\.srrep\.key_out is 'energy' in the archive but 'e_rep'",
    ),
    "d3ts_parameter": (
        {**BASE, "d3ts": D3TS},
        {**BASE, "d3ts": _with_kwargs(D3TS, a1=0.74)},
        r"outputs\.d3ts\.a1 is 0\.75 in the archive but 0\.74 in the YAML",
    ),
    # Nested modules without weights: no state-dict key or shape changes.
    "activation": (
        BASE,
        {**BASE, "energy_mlp": _output(activation_fn="torch.nn.SiLU")},
        r"outputs\.energy_mlp\.mlp\.1 is GELU in the archive but SiLU in the YAML; outputs\.energy_mlp\.mlp\.3 is GELU",
    ),
    "activation_setting": (
        BASE,
        {**BASE, "energy_mlp": _output(activation_kwargs={"approximate": "tanh"})},
        r"outputs\.energy_mlp\.mlp\.1\.approximate is 'none' in the archive but 'tanh'",
    ),
    "module_only_in_yaml": (
        BASE,
        {**BASE, "energy_mlp": _output(last_linear=False)},
        r"outputs\.energy_mlp\.mlp\.5 exists only in the YAML",
    ),
    "module_only_in_archive": (
        {**BASE, "energy_mlp": _output(last_linear=False)},
        BASE,
        r"outputs\.energy_mlp\.mlp\.5 exists only in the archive",
    ),
}


@pytest.mark.parametrize(
    ("archive_outputs", "yaml_outputs", "message"), INDEXED_MISMATCHES.values(), ids=INDEXED_MISMATCHES.keys()
)
def test_indexed_archive_that_does_not_match_yaml_raises(tmp_path, archive_outputs, yaml_outputs, message):
    archive, _ = _write_archive(tmp_path, archive_outputs, indexed=True)
    with pytest.raises(ValueError, match=message):
        _convert(tmp_path, archive, yaml_outputs)
    assert not (tmp_path / "converted.pt").exists()


SWAPPED_HEADS = {"second": TWO_HEADS["second"], "first": TWO_HEADS["first"], "atomic_sum": SUM}


@pytest.mark.parametrize("yaml_outputs", [TWO_HEADS, SWAPPED_HEADS], ids=["right_order", "swapped"])
def test_indexed_outputs_that_cannot_be_told_apart_raise(tmp_path, yaml_outputs):
    hidden = {"first": ["key_out"], "second": ["key_out"]}
    archive, _ = _write_archive(tmp_path, TWO_HEADS, indexed=True, hidden=hidden)
    with pytest.raises(ValueError, match=r"output 1 .*apart from output 0, so the mapping cannot be verified"):
        _convert(tmp_path, archive, yaml_outputs)
    assert not (tmp_path / "converted.pt").exists()


def test_one_known_key_tells_indexed_outputs_apart(tmp_path):
    archive, weights = _write_archive(tmp_path, TWO_HEADS, indexed=True, hidden={"second": ["key_out"]})
    with pytest.raises(ValueError, match=r"output 0 .*key_out is 'energy' in the archive but 'extra'"):
        _convert(tmp_path, archive, SWAPPED_HEADS)
    with pytest.warns(UserWarning, match=r"could not be checked against the YAML: outputs\.second\.key_out$"):
        _, _, out = _convert(tmp_path, archive, TWO_HEADS)
    _assert_weights(out, weights)


def test_indexed_outputs_with_equal_known_keys_convert_in_order(tmp_path):
    outputs = {"energy_mlp": _output(), "shift_a": SHIFT, "shift_b": SHIFT, "atomic_sum": SUM}
    archive, weights = _write_archive(tmp_path, outputs, indexed=True)
    _, _, out = _convert(tmp_path, archive, outputs)
    _assert_weights(out, weights)


@pytest.mark.parametrize(
    ("name", "spec", "hidden"),
    [
        ("srrep", SRREP, ["cutoff_fn"]),
        ("lrcoulomb", LRCOULOMB, ["key_in"]),
        ("dftd3", DFTD3, ["s8", "a1"]),
    ],
)
def test_settings_the_archive_does_not_expose_give_a_warning(tmp_path, name, spec, hidden):
    outputs = {**BASE, name: spec}
    archive, _ = _write_archive(tmp_path, outputs, indexed=True, hidden={name: hidden})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _convert(tmp_path, archive, outputs)
    assert _unchecked_settings(caught) == [f"outputs.{name}.{key}" for key in hidden]


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize(
    ("tabulated", "learned", "class_names"),
    [
        ("dftd3", "d3bj", None),
        ("d3bj", "dftd3", None),
        ("dftd3", "d3ts", None),
        ("d3bj", "d3ts", None),
        ("dftd3", "d3bj", {"dftd3": "D3BJ"}),
        ("dftd3", "disp", None),
    ],
)
def test_archive_with_tabulated_and_learned_dispersion_raises(tmp_path, tabulated, learned, class_names, indexed):
    outputs = {**BASE, tabulated: DFTD3, learned: D3TS}
    archive, _ = _write_archive(tmp_path, outputs, indexed=indexed, class_names=class_names)
    with pytest.raises(ValueError, match="leads to double dispersion correction"):
        _convert(tmp_path, archive, outputs)
    assert not (tmp_path / "converted.pt").exists()


@pytest.mark.parametrize("indexed", [False, True])
def test_archive_with_two_tabulated_dispersion_outputs_raises(tmp_path, indexed):
    # Only one set of D3 parameters fits in the metadata; the second term would vanish silently.
    outputs = {**BASE, "dftd3": DFTD3, "d3bj": _module("DFTD3", s8=1.5, a1=0.4, a2=5.0, s6=1.0)}
    archive, _ = _write_archive(tmp_path, outputs, indexed=indexed)
    with pytest.raises(ValueError, match="2 tabulated dispersion"):
        _convert(tmp_path, archive, outputs)
    assert not (tmp_path / "converted.pt").exists()


def test_indexed_archive_needs_named_yaml_outputs(tmp_path):
    archive, _ = _write_archive(tmp_path, BASE, indexed=True)
    with pytest.raises(TypeError, match="mapping of names"):
        _convert(tmp_path, archive, list(BASE.values()))
    assert not (tmp_path / "converted.pt").exists()


def test_named_archive_converts_with_archive_lr_parameters(tmp_path):
    archive, weights = _write_archive(tmp_path, WITH_LR, indexed=False)
    # As with the shipped aimnet2.yaml, dispersion is found without a YAML entry.
    outputs = {name: spec for name, spec in WITH_LR.items() if name != "dftd3"}
    outputs["lrcoulomb"] = _with_kwargs(LRCOULOMB, rc=4.6)
    _, metadata, out = _convert(tmp_path, archive, outputs)
    _assert_weights(out, _without_lr(weights), added=["outputs.srcoulomb.rc"])
    assert metadata["coulomb_sr_rc"] == pytest.approx(4.1)
    assert metadata["d3_params"] == pytest.approx({"s8": 0.25, "a1": 0.35, "a2": 4.5, "s6": 0.9})


@pytest.mark.parametrize("indexed", [False, True])
def test_lrcoulomb_without_rc_raises(tmp_path, indexed):
    def edit(model):
        del model.outputs.lrcoulomb.rc

    outputs = {**BASE, "lrcoulomb": LRCOULOMB}
    archive, _ = _write_archive(tmp_path, outputs, indexed=indexed, edit=edit)
    with pytest.raises(KeyError, match="'rc' attribute is missing"):
        _convert(tmp_path, archive, outputs)
    assert not (tmp_path / "converted.pt").exists()


@pytest.mark.parametrize(
    ("archive_outputs", "yaml_outputs", "keys"),
    [
        (BASE, {**BASE, "extra": _output("extra")}, ["Missing from the archive: ['outputs.extra.mlp.0.weight'"]),
        # Nothing is missing here: only leftover weights reveal the wrong YAML.
        ({**BASE, "extra": _output("extra")}, BASE, ["Not in the model: ['outputs.extra.mlp.0.weight'"]),
        (
            BASE,
            _renamed(BASE, "energy_mlp", "energy"),
            ["Missing from the archive: ['outputs.energy.mlp", "Not in the model: ['outputs.energy_mlp.mlp"],
        ),
    ],
    ids=["missing", "unexpected", "renamed"],
)
def test_key_mismatch_raises_and_writes_no_file(tmp_path, archive_outputs, yaml_outputs, keys):
    archive, _ = _write_archive(tmp_path, archive_outputs, indexed=False)
    with pytest.raises(RuntimeError, match="Check that the YAML describes the architecture") as excinfo:
        _convert(tmp_path, archive, yaml_outputs)
    for text in keys:
        assert text in str(excinfo.value)
    assert not (tmp_path / "converted.pt").exists()


def test_indexed_archive_with_leftover_weights_raises(tmp_path):
    def edit(model):
        model.register_buffer("leftover", torch.ones(2))

    archive, _ = _write_archive(tmp_path, BASE, indexed=True, edit=edit)
    with pytest.raises(RuntimeError, match=r"Not in the model: \['leftover'\]"):
        _convert(tmp_path, archive, BASE)
    assert not (tmp_path / "converted.pt").exists()


def test_misspelled_species_buffer_is_ignored_only_by_the_converter(tmp_path):
    archive, weights = _write_archive(tmp_path, BASE, indexed=False)
    assert "impemented_species" in torch.jit.load(str(archive)).state_dict()
    _, _, out = _convert(tmp_path, archive, BASE)
    _assert_weights(out, weights)
    assert validate_state_dict_keys([], ["impemented_species"]) == ([], ["impemented_species"])


def test_species_list_of_the_archive_is_compared_with_the_weights(tmp_path):
    def species_warnings(archive, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, metadata, _ = _convert(tmp_path, archive, BASE, **kwargs)
        return metadata["implemented_species"], [str(w.message) for w in caught if "species" in str(w.message)]

    archive, _ = _write_archive(tmp_path, BASE, indexed=False)
    assert species_warnings(archive) == ([1, 6], [])

    archive, _ = _write_archive(tmp_path, BASE, indexed=False, listed_species=[6, 1, 8])
    species, messages = species_warnings(archive)
    assert species == [1, 6]
    assert len(messages) == 1
    assert "lists the species [1, 6, 8], but its afv.weight has parameters for [1, 6]" in messages[0]

    assert species_warnings(archive, implemented_species=[6]) == ([6], [])


def test_yaml_may_add_dipole_and_quadrupole_heads(tmp_path):
    archive, weights = _write_archive(tmp_path, BASE, indexed=False)
    outputs = {**BASE, "dipole": _module("Dipole"), "quadrupole": _module("Quadrupole")}
    model, _, out = _convert(tmp_path, archive, outputs)
    _assert_weights(out, weights, added=["outputs.dipole.mass", "outputs.quadrupole.mass"])
    reference = build_module(_module("Dipole")).mass
    assert torch.equal(model.outputs.dipole.mass, reference)
    assert torch.equal(model.outputs.quadrupole.mass, reference)


def test_yaml_may_not_add_other_constant_heads(tmp_path):
    archive, _ = _write_archive(tmp_path, BASE, indexed=False)
    with pytest.raises(RuntimeError, match=r"outputs\.srrep\.params\.weight"):
        _convert(tmp_path, archive, {**BASE, "srrep": SRREP})
    with pytest.raises(RuntimeError, match=r"outputs\.moment\.mass"):
        _convert(tmp_path, archive, {**BASE, "moment": _module("Dipole")})


class HeadWithMass(nn.Module):
    """A head whose ``mass`` is a weight, unlike the constant table of ``Dipole``."""

    def __init__(self):
        super().__init__()
        self.mass = nn.Parameter(torch.randn(3))


@pytest.mark.parametrize("name", ["dipole", "quadrupole"])
def test_missing_mass_of_another_class_is_not_tolerated(tmp_path, name):
    archive, _ = _write_archive(tmp_path, BASE, indexed=False)
    with pytest.raises(RuntimeError, match=rf"Missing from the archive: \['outputs\.{name}\.mass'\]"):
        _convert(tmp_path, archive, {**BASE, name: {"class": f"{__name__}.HeadWithMass"}})
    assert not (tmp_path / "converted.pt").exists()


def test_convert_command_fails_without_writing_a_file(tmp_path):
    from aimnet.cli import cli

    archive, _ = _write_archive(tmp_path, {**BASE, "srrep": SRREP}, indexed=True)
    out = tmp_path / "converted.pt"
    runner = click.testing.CliRunner()

    config = _write_yaml(tmp_path, {**BASE, "lrcoulomb": LRCOULOMB})
    assert runner.invoke(cli, ["convert", str(archive), str(config), str(out)]).exit_code != 0
    assert not out.exists()

    named, _ = _write_archive(tmp_path, {**BASE, "srrep": SRREP}, indexed=False)
    config = _write_yaml(tmp_path, BASE)
    result = runner.invoke(cli, ["convert", str(named), str(config), str(out)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # any other exception reaches the user as a traceback
    assert "Error: The weights in" in result.output
    assert not out.exists()

    archive, _ = _write_archive(tmp_path, {**BASE, "srrep": SRREP}, indexed=True)
    config = _write_yaml(tmp_path, {**BASE, "srrep": SRREP})
    assert runner.invoke(cli, ["convert", str(archive), str(config), str(out)]).exit_code == 0
    assert out.exists()
