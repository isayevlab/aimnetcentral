"""Tests for AIMNet2EnsembleCalculator."""

from unittest.mock import Mock, call

import pytest
import torch

from aimnet.calculators import AIMNet2Calculator, AIMNet2EnsembleCalculator, ensemble


def _calculator(**outputs):
    calc = Mock(spec=AIMNet2Calculator)
    calc.eval.return_value = outputs
    return calc


@pytest.mark.parametrize("batched", [False, True], ids=["single", "batch"])
def test_ensemble_statistics(batched: bool):
    energy = torch.tensor(2.0)
    charges = torch.tensor([-1.0, 1.0])
    forces = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    forces_std = torch.tensor([5.0, 2.0])
    max_force_std = torch.tensor(5.0)
    if batched:
        energy = torch.stack([energy, 2 * energy])
        charges = torch.stack([charges, 2 * charges])
        forces = torch.stack([forces, 2 * forces])
        forces_std = torch.stack([forces_std, 2 * forces_std])
        max_force_std = torch.stack([max_force_std, 2 * max_force_std])
    members = [
        _calculator(energy=energy, charges=charges, forces=forces, spin_charges=charges, stress=torch.eye(3)),
        _calculator(energy=3 * energy, charges=3 * charges, forces=3 * forces, spin_charges=3 * charges),
    ]
    calc = AIMNet2EnsembleCalculator(members)
    data = {"coord": torch.zeros_like(forces)}
    result = calc(data, forces=True, validate_species=False)

    expected = {
        "energy": 2 * energy,
        "energy_std": energy,
        "charges": 2 * charges,
        "charges_std": charges.abs(),
        "spin_charges": 2 * charges,
        "forces": 2 * forces,
        "forces_std": forces_std,
        "max_force_std": max_force_std,
    }
    assert result.keys() == expected.keys()
    for key, value in expected.items():
        torch.testing.assert_close(result[key], value, rtol=0, atol=0)
    for member in members:
        member.eval.assert_called_once_with(data, forces=True, stress=False, hessian=False, validate_species=False)

    rotation = torch.tensor([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    for member in members:
        member.eval.return_value["forces"] = member.eval.return_value["forces"] @ rotation
    rotated = calc.eval(data, forces=True)
    torch.testing.assert_close(rotated["forces_std"], forces_std)
    torch.testing.assert_close(rotated["max_force_std"], max_force_std)


def test_single_member_has_zero_disagreement():
    calc = AIMNet2EnsembleCalculator([_calculator(energy=torch.tensor(1.0), forces=torch.ones(2, 3))])
    result = calc({}, forces=True)
    torch.testing.assert_close(result["energy_std"], torch.tensor(0.0))
    torch.testing.assert_close(result["forces_std"], torch.zeros(2))
    torch.testing.assert_close(result["max_force_std"], torch.tensor(0.0))
    assert "charges_std" not in result


def test_ragged_outputs():
    hessians = [torch.ones(1, 3, 1, 3), torch.ones(2, 3, 2, 3)]
    forces = [torch.ones(1, 3), torch.ones(2, 3)]
    stress = torch.eye(3)
    calc = AIMNet2EnsembleCalculator([
        _calculator(hessian=hessians, forces=forces, stress=stress),
        _calculator(hessian=[3 * h for h in hessians], forces=[3 * f for f in forces], stress=3 * stress),
    ])
    result = calc({}, forces=True, stress=True, hessian=True)
    torch.testing.assert_close(result["hessian"], [2 * h for h in hessians])
    torch.testing.assert_close(result["forces"], [2 * f for f in forces])
    torch.testing.assert_close(result["stress"], 2 * stress)
    torch.testing.assert_close(result["forces_std"], [torch.full((1,), 3**0.5), torch.full((2,), 3**0.5)])
    torch.testing.assert_close(result["max_force_std"], [torch.tensor(3**0.5), torch.tensor(3**0.5)])


@pytest.mark.parametrize("model", ["wb97m-d3", "aimnet2", "aimnet2-wb97m-d3_1"])
def test_registry_family_members(monkeypatch: pytest.MonkeyPatch, model: str):
    constructor = Mock()
    monkeypatch.setattr(ensemble, "AIMNet2Calculator", constructor)

    AIMNet2EnsembleCalculator(model, device="cpu")

    assert constructor.call_args_list == [call(f"aimnet2-wb97m-d3_{i}", device="cpu") for i in range(4)]


def test_explicit_members(monkeypatch: pytest.MonkeyPatch, tmp_path):
    constructor = Mock()
    monkeypatch.setattr(ensemble, "AIMNet2Calculator", constructor)
    monkeypatch.setattr(ensemble, "_pin_hf_revision", lambda repo_id, kw: kw)
    hf_dir = tmp_path / "hf_ensemble"
    hf_dir.mkdir()

    AIMNet2EnsembleCalculator("org/model", members=[0, 1], device="cpu")
    AIMNet2EnsembleCalculator(str(hf_dir), members=[0, 1], device="cpu")
    AIMNet2EnsembleCalculator("aimnet2", members=[0, 2], device="cpu")

    assert constructor.call_args_list == [
        call("org/model", ensemble_member=0, device="cpu"),
        call("org/model", ensemble_member=1, device="cpu"),
        call(str(hf_dir), ensemble_member=0, device="cpu"),
        call(str(hf_dir), ensemble_member=1, device="cpu"),
        call("aimnet2-wb97m-d3_0", device="cpu"),
        call("aimnet2-wb97m-d3_2", device="cpu"),
    ]


def test_sequence_wraps_models(monkeypatch: pytest.MonkeyPatch):
    constructor = Mock(return_value=None)
    monkeypatch.setattr(AIMNet2Calculator, "__init__", constructor)
    monkeypatch.setattr(AIMNet2Calculator, "eval", lambda self, *args, **kwargs: {"energy": torch.tensor(4.0)})
    model = torch.nn.Identity()
    calc = AIMNet2EnsembleCalculator([_calculator(energy=torch.tensor(1.0)), model, "aimnet2"], device="cpu")

    assert constructor.call_args_list == [call(model, device="cpu"), call("aimnet2", device="cpu")]
    torch.testing.assert_close(calc({})["energy"], torch.tensor(3.0))


def test_invalid_ensemble(monkeypatch: pytest.MonkeyPatch, tmp_path):
    subdir = tmp_path / "checkpoints"
    subdir.mkdir()
    checkpoint = subdir / "model.pt"
    checkpoint.write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="at least one member"):
        AIMNet2EnsembleCalculator([])
    with pytest.raises(ValueError, match="at least one member"):
        AIMNet2EnsembleCalculator("aimnet2", members=[])
    with pytest.raises(ValueError, match="out of range"):
        AIMNet2EnsembleCalculator("aimnet2", members=[99])
    with pytest.raises(ValueError, match="must be an integer"):
        AIMNet2EnsembleCalculator("aimnet2", members=[True])
    with pytest.raises(ValueError, match="duplicate member index"):
        AIMNet2EnsembleCalculator("aimnet2", members=[0, 0])
    with pytest.raises(ValueError, match="members is only supported"):
        AIMNet2EnsembleCalculator([_calculator(energy=torch.tensor(1.0))], members=[0])
    with pytest.raises(ValueError, match="No ensemble members found"):
        AIMNet2EnsembleCalculator(str(checkpoint), members=[0, 1])
    with pytest.raises(ValueError, match="No ensemble members found"):
        AIMNet2EnsembleCalculator("checkpoints/model.pt", members=[0, 1])
    with pytest.raises(ValueError, match="No ensemble members found"):
        AIMNet2EnsembleCalculator("unknown-model")


def test_ensemble_validation_and_finite_grad():
    from types import MappingProxyType

    # Reject incompatible model families (including read-only MappingProxyType metadata)
    m_wb = _calculator(energy=torch.tensor(1.0))
    m_wb.metadata = MappingProxyType({"family": "wb97m-d3"})
    m_b97 = _calculator(energy=torch.tensor(1.0))
    m_b97.metadata = MappingProxyType({"family": "b973c"})
    with pytest.raises(ValueError, match="incompatible families"):
        AIMNet2EnsembleCalculator([m_wb, m_b97])

    # Accept cpu/cpu:0 and cuda/cuda:0 aliases; reject genuinely mismatched devices
    assert ensemble._normalize_device("cpu") == ensemble._normalize_device("cpu:0")
    assert ensemble._normalize_device("cuda") == ensemble._normalize_device("cuda:0")
    m_cpu = _calculator(energy=torch.tensor(1.0))
    m_cpu.device = "cpu"
    m_cuda = _calculator(energy=torch.tensor(1.0))
    m_cuda.device = "cuda:0"
    with pytest.raises(ValueError, match="same device"):
        AIMNet2EnsembleCalculator([m_cpu, m_cuda])

    # Missing requested output raises instead of silently dropping
    calc_missing = AIMNet2EnsembleCalculator([
        _calculator(energy=torch.tensor(1.0), stress=torch.eye(3)),
        _calculator(energy=torch.tensor(2.0)),
    ])
    with pytest.raises(ValueError, match="stress"):
        calc_missing({}, stress=True)

    # Non-floating tensors (e.g. numbers) are skipped without crashing mean()
    calc_int = AIMNet2EnsembleCalculator([
        _calculator(energy=torch.tensor(1.0), numbers=torch.tensor([8, 1, 1])),
        _calculator(energy=torch.tensor(3.0), numbers=torch.tensor([8, 1, 1])),
    ])
    out_int = calc_int({})
    assert "numbers" not in out_int
    torch.testing.assert_close(out_int["energy"], torch.tensor(2.0))

    # Finite gradient through forces_std at exact agreement (zero variance), including float16
    for dtype in (torch.float32, torch.float16):
        f = torch.ones(2, 3, dtype=dtype, requires_grad=True)
        stats = ensemble._ensemble_stats("forces", [f, f])
        stats["forces_std"].sum().backward()
        assert f.grad is not None and torch.isfinite(f.grad).all()

    # NaN forces must propagate as NaN rather than reporting zero disagreement
    f_nan = torch.tensor([[float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0]])
    nan_stats = ensemble._ensemble_stats("forces", [f_nan, torch.zeros_like(f_nan)])
    assert torch.isnan(nan_stats["forces_std"][0])
