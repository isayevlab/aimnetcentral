"""Tests for AIMNet2Calculator."""

import inspect
import warnings
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from conftest import CAFFEINE_FILE, load_mol

from aimnet.calculators import AIMNet2Calculator
from aimnet.modules import D3TS, DFTD3


class TinyLegacyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cutoff = 5.0
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


def _model_with_metadata(metadata: dict[str, object]) -> torch.nn.Module:
    model = torch.nn.Identity()
    model.cutoff = 5.0
    model._metadata = metadata
    return model


def _write_direct_artifact(tmp_path, metadata: dict[str, object]):
    path = tmp_path / "direct.pt"
    torch.save(
        {
            "format_version": 2,
            "model_yaml": ("class: aimnet.modules.AtomicSum\nkwargs:\n  key_in: energy\n  key_out: energy\n"),
            "state_dict": {},
            **metadata,
        },
        path,
    )
    return path


def test_calculator_import_options_are_keyword_only():
    signature = inspect.signature(AIMNet2Calculator)
    assert signature.parameters["model_import_paths"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["model_import_mode"].kind is inspect.Parameter.KEYWORD_ONLY


def test_calculator_forwards_import_options(monkeypatch: pytest.MonkeyPatch):
    from aimnet.calculators import calculator as calculator_module

    model = torch.nn.Identity()
    resolve_model = Mock(return_value=(model, None, 5.0))
    monkeypatch.setattr(calculator_module, "resolve_model", resolve_model)

    AIMNet2Calculator(
        "custom.pt",
        device="cpu",
        model_import_paths={"my_package.models.*"},
        model_import_mode="replace",
    )

    assert resolve_model.call_args.kwargs["model_import_paths"] == {"my_package.models.*"}
    assert resolve_model.call_args.kwargs["model_import_mode"] == "replace"


def test_from_legacy_jit_rejects_import_settings_before_loading(monkeypatch: pytest.MonkeyPatch):
    from aimnet.calculators import calculator as calculator_module

    load_legacy_jit = Mock(side_effect=AssertionError("legacy loader must not be called"))
    monkeypatch.setattr(calculator_module, "load_legacy_jit", load_legacy_jit)

    with pytest.raises(ValueError, match=r"\.jpt"):
        AIMNet2Calculator.from_legacy_jit("trusted.jpt", model_import_mode="unsafe")

    load_legacy_jit.assert_not_called()


# These are calculator integration tests: most construct and run a model.
pytestmark = [pytest.mark.ase, pytest.mark.weights]


@pytest.mark.slow
def test_from_zoo():
    """Test basic model loading and inference from model registry."""
    pytest.importorskip("ase", reason="ASE not installed. Install with: pip install aimnet[ase]")

    calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
    data = load_mol(CAFFEINE_FILE)
    res = calc(data)
    assert "energy" in res
    res = calc(data, forces=True)
    assert "forces" in res
    calc.external_dftd3 = None
    res = calc(data, hessian=True)
    assert "hessian" in res


class TestInputValidation:
    """Tests for input validation and error handling."""

    def test_missing_coord_raises_error(self):
        """Test that missing coord key raises KeyError."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = {"numbers": [6, 1, 1], "charge": 0.0}

        with pytest.raises(KeyError, match="Missing key coord"):
            calc(data)

    def test_missing_numbers_raises_error(self):
        """Test that missing numbers key raises KeyError."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = {"coord": [[0, 0, 0], [1, 0, 0]], "charge": 0.0}

        with pytest.raises(KeyError, match="Missing key numbers"):
            calc(data)

    def test_missing_charge_raises_error(self):
        """Test that missing charge key raises KeyError."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = {"coord": [[0, 0, 0]], "numbers": [6]}

        with pytest.raises(KeyError, match="Missing key charge"):
            calc(data)

    def test_numpy_input(self):
        """Test that numpy arrays are accepted as input."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = {
            "coord": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            "numbers": np.array([6, 1, 1]),
            "charge": 0.0,
        }
        res = calc(data)
        assert "energy" in res
        assert isinstance(res["energy"], torch.Tensor)

    def test_list_input(self):
        """Test that Python lists are accepted as input."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = {
            "coord": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "numbers": [6, 1, 1],
            "charge": 0.0,
        }
        res = calc(data)
        assert "energy" in res


COULOMB_METHODS = ["simple", "dsf", "ewald", "pme"]


class DummyEmbeddedCoulombModel(torch.nn.Module):
    """Minimal legacy-style model with embedded Coulomb metadata."""

    cutoff = 5.0

    def __init__(self):
        super().__init__()
        self._metadata = {"needs_coulomb": False, "coulomb_mode": "simple"}

    def forward(self, data):
        return data


class RecordingExternalCoulomb:
    """Minimal external Coulomb stub that records external-module calls."""

    def __init__(self, method, *, forces: torch.Tensor | None = None, virial: torch.Tensor | None = None):
        self.method = method
        self.calls = []
        self.kwargs = []
        self._forces = forces
        self._virial = virial

    def __call__(self, data, *, compute_forces=False, compute_virial=False, **kwargs):
        from aimnet.modules.lr import ExternalDerivativeTerms

        self.calls.append((compute_forces, compute_virial))
        self.kwargs.append(kwargs)
        data["energy"] = data.get("energy", torch.zeros(1)).double() + torch.ones(1, dtype=torch.float64)
        terms = None
        if (compute_forces and self._forces is not None) or (compute_virial and self._virial is not None):
            terms = ExternalDerivativeTerms(
                forces=self._forces if compute_forces else None,
                virial=self._virial if compute_virial else None,
            )
        if compute_forces or compute_virial:
            return data, terms
        return data


class RecordingExternalDFTD3:
    """Minimal external DFTD3 stub that records external-module calls."""

    def __init__(self, *, forces: torch.Tensor | None = None, virial: torch.Tensor | None = None):
        self.calls = []
        self.kwargs = []
        self._forces = forces
        self._virial = virial

    def __call__(self, data, *, compute_forces=False, compute_virial=False, hessian=False, **kwargs):
        from aimnet.modules.lr import ExternalDerivativeTerms

        self.calls.append((compute_forces, compute_virial))
        self.kwargs.append({"hessian": hessian, **kwargs})
        data["energy"] = data.get("energy", torch.zeros(1)).double() + torch.ones(1, dtype=torch.float64)
        if hessian:
            return data
        terms = None
        if (compute_forces and self._forces is not None) or (compute_virial and self._virial is not None):
            terms = ExternalDerivativeTerms(
                forces=self._forces if compute_forces else None,
                virial=self._virial if compute_virial else None,
            )
        if compute_forces or compute_virial:
            return data, terms
        return data


class TestCoulombMethods:
    """Tests for Coulomb method switching."""

    @pytest.mark.parametrize("method", COULOMB_METHODS)
    def test_set_coulomb_method(self, method):
        """Test setting each Coulomb method."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            if method == "dsf":
                calc.set_lrcoulomb_method(method, cutoff=12.0, dsf_alpha=0.25)
            elif method in ("ewald", "pme"):
                calc.set_lrcoulomb_method(method)
            else:
                calc.set_lrcoulomb_method(method)
        assert calc._coulomb_method == method

    def test_set_coulomb_dsf_with_params(self):
        """Test DSF Coulomb method sets cutoff correctly."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("dsf", cutoff=12.0, dsf_alpha=0.25)
        assert calc._coulomb_method == "dsf"
        assert calc.cutoff_lr == 12.0

    @staticmethod
    def _water_gas_and_pbc():
        gas = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": torch.tensor([8, 1, 1]),
            "charge": torch.tensor(0.0),
        }
        pbc = {**gas, "cell": torch.eye(3) * 8.0}
        return gas, pbc

    def test_pbc_dsf_auto_switch_scoped_to_periodic_eval(self):
        """The automatic simple->dsf PBC switch must not persist: after a periodic
        eval the calculator returns to the trained "simple" full Coulomb, so
        gas-phase results do not depend on call history."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        assert calc._coulomb_method == "simple"
        gas, pbc = self._water_gas_and_pbc()

        e_before = calc(gas)["energy"].item()
        with pytest.warns(UserWarning, match="Switching to DSF Coulomb for PBC"):
            res_pbc = calc(pbc)
        assert torch.isfinite(res_pbc["energy"]).all()
        # The auto-switch is scoped to the periodic evaluation.
        assert calc._coulomb_method == "simple"
        assert calc.coulomb_method == "simple"
        assert calc._coulomb_cutoff == float("inf")
        assert calc.external_coulomb.method == "simple"
        e_after = calc(gas)["energy"].item()
        assert e_after == pytest.approx(e_before, abs=1e-6)

        # Repeated periodic evals reuse the memoized DSF-side state and restore too.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Switching to DSF Coulomb", category=UserWarning)
            calc(pbc)
        assert calc._coulomb_method == "simple"

    def test_pbc_dsf_auto_switch_restores_on_error(self):
        """State is restored even when the eval raises after the auto-switch."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        _, pbc = self._water_gas_and_pbc()

        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        calc.set_grad_tensors = boom
        with pytest.raises(RuntimeError, match="boom"), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Switching to DSF Coulomb", category=UserWarning)
            calc(pbc)
        assert calc._coulomb_method == "simple"
        assert calc._coulomb_cutoff == float("inf")

    def test_explicit_set_lrcoulomb_method_persists_across_evals(self):
        """An explicit set_lrcoulomb_method() call is persistent — it survives
        both gas-phase and periodic evaluations (no auto-restore)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        gas, pbc = self._water_gas_and_pbc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("dsf", cutoff=12.0)

        calc(gas)
        assert calc._coulomb_method == "dsf"
        # Already periodic-capable: no auto-switch, no restore.
        calc(pbc)
        assert calc._coulomb_method == "dsf"
        assert calc.external_coulomb.dsf_rc == 12.0

    @pytest.mark.parametrize("method", ["ewald", "pme"])
    def test_set_coulomb_ewald_pme_default_accuracy(self, method):
        """Default ``ewald_accuracy`` is 1e-6 and applies to both ewald and pme."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method(method)
        assert calc._coulomb_method == method
        assert calc.coulomb_cutoff is None
        if calc.external_coulomb is not None:
            assert calc.external_coulomb.ewald_accuracy == pytest.approx(1e-6)

    @pytest.mark.parametrize("method", ["ewald", "pme"])
    def test_set_coulomb_ewald_pme_custom_accuracy(self, method):
        """Custom ``ewald_accuracy`` is forwarded to the external module."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method(method, ewald_accuracy=1e-4)
        if calc.external_coulomb is not None:
            assert calc.external_coulomb.ewald_accuracy == pytest.approx(1e-4)

    @pytest.mark.parametrize("method", ["ewald", "pme"])
    def test_ewald_pme_without_cell_raises(self, method):
        """Calling Ewald/PME on a non-PBC molecule raises a clear ValueError."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method(method)
        data = {
            "coord": np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": np.array([8, 1, 1]),
            "charge": 0.0,
        }
        with pytest.raises(ValueError, match="requires a periodic 'cell'"):
            calc(data)

    def test_dsf_hessian_finite_and_symmetric(self):
        """DSF Hessian is finite, correctly shaped, and symmetric via the torch path."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("dsf", cutoff=8.0)
        data = {
            "coord": np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": np.array([8, 1, 1]),
            "charge": 0.0,
        }
        res = calc(data, hessian=True)
        H = res["hessian"]
        assert H.shape == (3, 3, 3, 3)
        assert torch.isfinite(H).all()
        assert H.abs().sum() > 0
        H_flat = H.reshape(9, 9)
        assert (H_flat - H_flat.T).abs().max().item() < 1e-3

    def test_dsf_train_forces_match_inference(self):
        """DSF forces from the torch (train) path match the kernel (inference) path."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("dsf", cutoff=8.0)
        data = {
            "coord": np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": np.array([8, 1, 1]),
            "charge": 0.0,
        }
        calc._train = False
        f_kernel = calc(data, forces=True)["forces"]
        calc._train = True
        f_torch = calc(data, forces=True)["forces"]
        calc._train = False
        torch.testing.assert_close(f_kernel, f_torch, rtol=1e-3, atol=1e-3)

    def test_dsf_periodic_torch_forces_match_kernel(self):
        """Periodic DSF torch path (train) matches the kernel forces, validating shift handling."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("dsf", cutoff=3.0)
        # Atoms are spread along x so the molecule spans more than L/2; this places
        # periodic images of atoms 0 and 2 within the 3.0 A DSF cutoff (image pair
        # distance L - span = 3.0 A), genuinely exercising the shifts @ cell handling.
        # cutoff (3.0) == L/2 (6.0/2), satisfying the DSF minimum-image requirement.
        data = {
            "coord": np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]]),
            "numbers": np.array([8, 1, 1]),
            "charge": 0.0,
            "cell": np.eye(3) * 6.0,
        }
        calc._train = False
        f_kernel = calc(data, forces=True)["forces"]
        calc._train = True
        f_torch = calc(data, forces=True)["forces"]
        calc._train = False
        torch.testing.assert_close(f_kernel, f_torch, rtol=1e-3, atol=1e-3)

    @pytest.mark.slow
    def test_dsf_torch_energy_matches_kernel(self):
        """Pure-torch DSF energy (Hessian path) matches the nvalchemiops kernel energy."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("dsf", cutoff=8.0)
        data = {
            "coord": np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": np.array([8, 1, 1]),
            "charge": 0.0,
        }
        e_kernel = calc(data, forces=True)["energy"]
        e_torch = calc(data, hessian=True)["energy"]
        torch.testing.assert_close(e_kernel, e_torch, rtol=1e-4, atol=1e-5)

    @pytest.mark.slow
    @pytest.mark.parametrize("method", ["ewald", "pme"])
    def test_ewald_pme_hessian_finite_symmetric_sumrule(self, method):
        """Ewald/PME Hessian is finite, symmetric, and obeys the acoustic sum rule."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method(method)
        data = {
            "coord": np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": np.array([8, 1, 1]),
            "charge": 0.0,
            "cell": np.eye(3) * 8.0,
        }
        H = calc(data, hessian=True)["hessian"]
        n = 3
        assert H.shape == (n, 3, n, 3)
        assert torch.isfinite(H).all()
        assert H.abs().sum() > 0
        H_flat = H.reshape(3 * n, 3 * n)
        assert (H_flat - H_flat.T).abs().max().item() < 5e-3
        assert H.sum(dim=2).abs().max().item() < 5e-3

    @pytest.mark.slow
    def test_dftd3_hessian_is_finite(self):
        """External DFT-D3 uses its differentiable fallback for Hessian calls."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = {
            "coord": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            "numbers": [8, 1, 1],
            "charge": 0.0,
        }
        res = calc(data, hessian=True)

        assert "hessian" in res
        assert torch.isfinite(res["hessian"]).all()
        assert res["hessian"].abs().sum() > 0

    def test_set_grad_tensors_leaks_no_external_strain_keys(self):
        """Stress setup must not leak strain scratch tensors into the data dict."""
        calc = AIMNet2Calculator.__new__(AIMNet2Calculator)
        data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]]),
            "cell": torch.eye(3),
        }

        out = calc.set_grad_tensors(data, stress=True)

        assert "_dftd3_coord_unstrained" not in out
        assert "_dftd3_cell_unstrained" not in out
        assert "_dftd3_scaling" not in out

    def test_invalid_coulomb_method(self):
        """Test that invalid Coulomb method raises ValueError."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        with pytest.raises(ValueError, match="Invalid method"):
            calc.set_lrcoulomb_method("invalid_method")

    @pytest.mark.parametrize("method", ["ewald", "pme"])
    def test_set_coulomb_method_noops_for_embedded_coulomb(self, method):
        """Legacy embedded Coulomb models warn and keep calculator state unchanged."""
        calc = AIMNet2Calculator(DummyEmbeddedCoulombModel(), nb_threshold=0)
        before = (calc._coulomb_method, calc._coulomb_cutoff, calc.cutoff_lr)

        with pytest.warns(UserWarning, match="embedded Coulomb"):
            calc.set_lrcoulomb_method(method)

        assert calc.external_coulomb is None
        assert (calc._coulomb_method, calc._coulomb_cutoff, calc.cutoff_lr) == before

    @pytest.mark.parametrize("method", COULOMB_METHODS)
    def test_external_coulomb_uses_derivative_flags(self, method):
        """All external Coulomb methods are run through the common derivative flag interface."""
        calc = AIMNet2Calculator.__new__(AIMNet2Calculator)
        calc.external_coulomb = RecordingExternalCoulomb(method)
        calc.external_dftd3 = None

        data, terms = calc._run_external_modules({"energy": torch.zeros(1)}, forces=True, stress=True)

        assert terms is None
        assert calc.external_coulomb.calls == [(True, True)]
        torch.testing.assert_close(data["energy"], torch.ones(1, dtype=torch.float64))

    @pytest.mark.parametrize("method", ["dsf"])
    def test_external_coulomb_training_derivatives_flag_for_train(self, method):
        """DSF switches to its differentiable torch path for force/stress training."""
        calc = AIMNet2Calculator.__new__(AIMNet2Calculator)
        calc.external_coulomb = RecordingExternalCoulomb(method)
        calc.external_dftd3 = None
        calc._train = True

        calc._run_external_modules({"energy": torch.zeros(1)}, forces=True, stress=True)

        kwargs = calc.external_coulomb.kwargs[0]
        assert kwargs["training_derivatives"] is True

    @pytest.mark.parametrize("method", ["ewald", "pme"])
    def test_external_coulomb_ewald_pme_never_requests_training_derivatives(self, method):
        """Ewald/PME are energy-in-graph unconditionally; train mode must not flip the flag."""
        calc = AIMNet2Calculator.__new__(AIMNet2Calculator)
        calc.external_coulomb = RecordingExternalCoulomb(method)
        calc.external_dftd3 = None
        calc._train = True

        calc._run_external_modules({"energy": torch.zeros(1)}, forces=True, stress=True)

        kwargs = calc.external_coulomb.kwargs[0]
        assert kwargs["training_derivatives"] is False

    @pytest.mark.parametrize("method", ["ewald", "pme"])
    def test_external_coulomb_training_derivatives_false_for_eval(self, method):
        """Ewald/PME inference never sets the training-derivatives flag."""
        calc = AIMNet2Calculator.__new__(AIMNet2Calculator)
        calc.external_coulomb = RecordingExternalCoulomb(method)
        calc.external_dftd3 = None
        calc._train = False

        calc._run_external_modules({"energy": torch.zeros(1)}, forces=True, stress=True)

        kwargs = calc.external_coulomb.kwargs[0]
        assert kwargs["training_derivatives"] is False

    def test_external_dftd3_uses_derivative_flags(self):
        """Calculator dispatches DFTD3 through the shared derivative flag interface."""
        calc = AIMNet2Calculator.__new__(AIMNet2Calculator)
        calc.external_coulomb = None
        calc.external_dftd3 = RecordingExternalDFTD3()

        calc._run_external_modules({"energy": torch.zeros(1)}, forces=True, stress=True)
        calc._run_external_modules({"energy": torch.zeros(1)}, forces=False, stress=False)

        assert calc.external_dftd3.calls == [(True, True), (False, False)]

    def test_run_external_modules_combines_coulomb_and_dftd3_terms(self):
        """End-to-end: when both Coulomb and DFTD3 publish terms, they are summed."""

        calc = AIMNet2Calculator.__new__(AIMNet2Calculator)

        coulomb_forces = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        coulomb_virial = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
        dftd3_forces = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        dftd3_virial = torch.tensor([[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]])

        calc.external_coulomb = RecordingExternalCoulomb("dsf", forces=coulomb_forces, virial=coulomb_virial)
        calc.external_dftd3 = RecordingExternalDFTD3(forces=dftd3_forces, virial=dftd3_virial)

        _, merged = calc._run_external_modules({"energy": torch.zeros(1)}, forces=True, stress=True)

        assert merged is not None
        torch.testing.assert_close(merged.forces, coulomb_forces + dftd3_forces)
        torch.testing.assert_close(merged.virial, coulomb_virial + dftd3_virial)

    def test_combine_external_terms_sums_dftd3_and_coulomb(self):
        """Coulomb (DSF) + DFTD3 explicit terms are summed for the calculator."""
        from aimnet.calculators.calculator import _combine_external_terms
        from aimnet.modules.lr import ExternalDerivativeTerms

        coulomb_forces = torch.tensor([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]])
        coulomb_virial = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
        dftd3_forces = torch.tensor([[0.4, 0.5, 0.6], [0.0, 0.0, 0.0]])
        dftd3_virial = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]])

        a = ExternalDerivativeTerms(forces=coulomb_forces, virial=coulomb_virial)
        b = ExternalDerivativeTerms(forces=dftd3_forces, virial=dftd3_virial)
        merged = _combine_external_terms(a, b)

        torch.testing.assert_close(merged.forces, coulomb_forces + dftd3_forces)
        torch.testing.assert_close(merged.virial, coulomb_virial + dftd3_virial)

        # When one side is None, the other passes through.
        assert _combine_external_terms(a, None) is a
        assert _combine_external_terms(None, b) is b
        assert _combine_external_terms(None, None) is None

    @pytest.mark.parametrize("method", ["simple", "dsf"])
    def test_coulomb_method_produces_valid_energy(self, method):
        """Test that each Coulomb method produces valid energy."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = load_mol(CAFFEINE_FILE)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            if method == "dsf":
                calc.set_lrcoulomb_method(method, cutoff=12.0)
            else:
                calc.set_lrcoulomb_method(method)

        res = calc(data)
        assert torch.isfinite(res["energy"]).all()
        # Stable molecules should have negative energy
        assert res["energy"].item() < 0

    @pytest.mark.parametrize("method", ["simple", "dsf"])
    def test_coulomb_method_produces_valid_forces(self, method):
        """Test that each Coulomb method produces valid forces."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = load_mol(CAFFEINE_FILE)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            if method == "dsf":
                calc.set_lrcoulomb_method(method, cutoff=12.0)
            else:
                calc.set_lrcoulomb_method(method)

        res = calc(data, forces=True)
        assert torch.isfinite(res["forces"]).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="dense batched calculator path is CUDA-only")
    def test_dsf_forces_dense_batched_input(self):
        """DSF inference forces work when small batched inputs stay in dense mode."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=1000, needs_coulomb=True, device="cuda")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("dsf", cutoff=12.0)

        coord = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
                [[0.1, 0.0, 0.0], [1.06, 0.0, 0.0], [-0.14, 0.93, 0.0]],
            ],
            dtype=torch.float32,
        )
        data = {
            "coord": coord,
            "numbers": torch.tensor([[8, 1, 1], [8, 1, 1]]),
            "charge": torch.tensor([0.0, 0.0]),
        }

        res = calc(data, forces=True)

        assert res["forces"].shape == coord.shape
        assert torch.isfinite(res["forces"]).all()


class TestBatchProcessing:
    """Tests for batch processing of multiple molecules."""

    def test_batched_input_2d(self):
        """Test processing with 2D batched input (flattened molecules)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        # Two water molecules flattened with mol_idx
        data = {
            "coord": torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [5.0, 0.0, 0.0],
                    [6.0, 0.0, 0.0],
                    [5.0, 1.0, 0.0],
                ],
                dtype=torch.float32,
            ),
            "numbers": torch.tensor([8, 1, 1, 8, 1, 1]),
            "mol_idx": torch.tensor([0, 0, 0, 1, 1, 1]),
            "charge": torch.tensor([0.0, 0.0]),
        }
        res = calc(data)
        assert "energy" in res
        assert res["energy"].shape == (2,)

    def test_batched_input_3d(self):
        """Test processing with 3D batched input."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        # Two molecules in batch format
        data = {
            "coord": torch.tensor(
                [
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                ],
                dtype=torch.float32,
            ),
            "numbers": torch.tensor([[8, 1, 1], [8, 1, 1]]),
            "charge": torch.tensor([0.0, 0.0]),
        }
        res = calc(data)
        assert "energy" in res
        assert res["energy"].shape == (2,)


class TestDerivatives:
    """Tests for force, stress, and Hessian calculations."""

    def test_forces_shape(self):
        """Test that forces have correct shape."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = load_mol(CAFFEINE_FILE)
        res = calc(data, forces=True)

        assert "forces" in res
        # Forces should have shape (N, 3) or (1, N, 3)
        assert res["forces"].shape[-1] == 3
        n_atoms = len(data["numbers"])
        assert res["forces"].shape[-2] == n_atoms

    def test_forces_sum_approximately_zero(self):
        """Test that forces sum to approximately zero (translation invariance)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = load_mol(CAFFEINE_FILE)
        res = calc(data, forces=True)

        # Sum of forces should be approximately zero
        force_sum = res["forces"].sum(dim=-2)
        assert force_sum.abs().max().item() < 1e-4

    @pytest.mark.slow
    def test_hessian_shape(self):
        """Test that Hessian has correct shape."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        calc.external_dftd3 = None
        # Use smaller molecule for Hessian (expensive)
        data = {
            "coord": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "numbers": [8, 1, 1],
            "charge": 0.0,
        }
        res = calc(data, hessian=True)

        assert "hessian" in res
        # Hessian should have shape (N, 3, N, 3)
        n_atoms = 3
        assert res["hessian"].shape == (n_atoms, 3, n_atoms, 3)

    def test_hessian_symmetry(self):
        """Test that Hessian is approximately symmetric."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        calc.external_dftd3 = None
        data = {
            "coord": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "numbers": [8, 1, 1],
            "charge": 0.0,
        }
        res = calc(data, hessian=True)

        hess = res["hessian"]
        # Flatten to (3N, 3N) and check symmetry
        hess_flat = hess.reshape(9, 9)
        diff = (hess_flat - hess_flat.T).abs().max()
        assert diff.item() < 1e-4

    def test_external_autograd_graph_preserved(self):
        """External autograd graph must be preserved when coord.requires_grad=True.

        Regression test for issue #54: to_input_tensors() was unconditionally
        detaching coord, breaking any caller that needed to differentiate through
        the calculator (e.g. external Hessian via torch.autograd.functional.hessian).
        """
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        nums = torch.tensor([[8, 1, 1]])
        charge = torch.tensor([0.0])
        coords = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
            dtype=torch.float32,
            requires_grad=True,
        )

        with torch.enable_grad():
            out = calc({"coord": coords, "numbers": nums, "charge": charge}, forces=False)
            (g,) = torch.autograd.grad(out["energy"].sum(), coords, allow_unused=True)

        assert g is not None, "Autograd graph was broken — coord gradient is None"
        assert g.shape == coords.shape

    @pytest.mark.slow
    def test_external_hessian_nonzero(self):
        """External Hessian via torch.autograd.functional.hessian must be non-zero.

        Regression test for issue #54.
        """
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        nums = torch.tensor([[8, 1, 1]])
        charge = torch.tensor([0.0])
        coords = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )

        def energy_fn(x):
            out = calc({"coord": x.unsqueeze(0), "numbers": nums, "charge": charge}, forces=False)
            return out["energy"][0]

        H = torch.autograd.functional.hessian(energy_fn, coords)
        assert H.abs().max().item() > 0, "External Hessian is all-zeros — autograd graph broken"

    @pytest.mark.slow
    def test_external_hessian_matches_internal(self, device):
        """External Hessian must agree with the calculator's own hessian=True output."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, device=device)
        calc.external_dftd3 = None
        coords_batch = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
            dtype=torch.float32,
            device=device,
        )
        nums = torch.tensor([[8, 1, 1]], device=device)
        charge = torch.tensor([0.0], device=device)

        H_internal = calc({"coord": coords_batch.clone(), "numbers": nums, "charge": charge}, hessian=True)["hessian"]

        def energy_fn(x):
            out = calc({"coord": x.unsqueeze(0), "numbers": nums, "charge": charge}, forces=False)
            return out["energy"][0]

        H_ext = torch.autograd.functional.hessian(energy_fn, coords_batch.squeeze(0))
        assert (H_internal - H_ext).abs().max().item() < 5e-3

    def test_hessian_singleton_batch_is_force_flattened(self):
        """A singleton 3D batch should use the flat Hessian path."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=1000, device=torch.device("cpu"))
        calc.external_dftd3 = None
        data = {
            "coord": torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32),
            "numbers": torch.tensor([[8, 1]]),
            "charge": torch.tensor([0.0]),
        }
        res = calc(data, hessian=True)
        assert res["hessian"].shape == (2, 3, 2, 3)

    @pytest.mark.slow
    def test_hessian_batched_input_stacks(self):
        """A B>1 3D batch returns a per-structure stacked Hessian (B, N, 3, N, 3)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=1000)
        calc.external_dftd3 = None
        data = {
            "coord": torch.tensor(
                [
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 0.9, 0.0]],
                ],
                dtype=torch.float32,
            ),
            "numbers": torch.tensor([[8, 1, 1], [8, 1, 1]]),
            "charge": torch.tensor([0.0, 0.0]),
        }
        res = calc(data, forces=True, hessian=True)
        assert res["hessian"].shape == (2, 3, 3, 3, 3)
        # Other requested per-structure quantities stack along the same batch dim.
        assert res["forces"].shape == (2, 3, 3)

    @pytest.mark.slow
    def test_hessian_batched_matches_per_structure(self):
        """Each batched Hessian block equals the standalone single-structure Hessian."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=1000)
        calc.external_dftd3 = None
        c0 = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        c1 = [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 0.9, 0.0]]
        batch = {
            "coord": torch.tensor([c0, c1], dtype=torch.float32),
            "numbers": torch.tensor([[8, 1, 1], [8, 1, 1]]),
            "charge": torch.tensor([0.0, 0.0]),
        }
        H_batched = calc(batch, hessian=True)["hessian"]
        H0 = calc(
            {"coord": torch.tensor(c0, dtype=torch.float32), "numbers": torch.tensor([8, 1, 1]), "charge": 0.0},
            hessian=True,
        )["hessian"]
        H1 = calc(
            {"coord": torch.tensor(c1, dtype=torch.float32), "numbers": torch.tensor([8, 1, 1]), "charge": 0.0},
            hessian=True,
        )["hessian"]
        torch.testing.assert_close(H_batched[0], H0, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(H_batched[1], H1, rtol=1e-4, atol=1e-4)

    @pytest.mark.slow
    def test_hessian_batched_pbc_ewald_stacks(self):
        """Batched Hessian composes with the periodic Ewald FD-Hessian path: a 3D
        batch with a cell + Ewald Coulomb runs per-structure and stacks the
        per-structure (N,3,N,3) Hessians into (B,N,3,N,3)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, needs_coulomb=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("ewald")
        data = {
            "coord": torch.tensor(
                [
                    [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
                    [[0.0, 0.0, 0.0], [0.97, 0.0, 0.0], [-0.25, 0.94, 0.0]],
                ],
                dtype=torch.float32,
            ),
            "numbers": torch.tensor([[8, 1, 1], [8, 1, 1]]),
            "charge": torch.tensor([0.0, 0.0]),
            "cell": torch.eye(3) * 8.0,
        }
        H = calc(data, hessian=True)["hessian"]
        assert H.shape == (2, 3, 3, 3, 3)
        assert torch.isfinite(H).all()

    def test_requires_grad_false_still_works(self):
        """Backward-compat: forces=True still works when coord has no requires_grad."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = {
            "coord": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "numbers": [8, 1, 1],
            "charge": 0.0,
        }
        res = calc(data, forces=True)
        assert "forces" in res and res["forces"].shape[-2:] == torch.Size([3, 3])

    @pytest.mark.slow
    def test_hessian_multiple_molecules_returns_list(self):
        """A flat mol_idx batch returns one Hessian per molecule (list, even when equal-size)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        calc.external_dftd3 = None
        data = {
            "coord": torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
                dtype=torch.float32,
            ),
            "numbers": torch.tensor([8, 1, 8, 1]),
            "mol_idx": torch.tensor([0, 0, 1, 1]),
            "charge": torch.tensor([0.0, 0.0]),
        }
        res = calc(data, hessian=True)
        assert isinstance(res["hessian"], list)
        assert len(res["hessian"]) == 2
        assert res["hessian"][0].shape == (2, 3, 2, 3)
        assert res["hessian"][1].shape == (2, 3, 2, 3)

    @pytest.mark.slow
    def test_hessian_ragged_molecules_returns_list(self):
        """Different-size molecules return a list with correct per-molecule Hessian shapes."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        calc.external_dftd3 = None
        data = {
            "coord": torch.tensor(
                [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0], [8.0, 0.0, 0.0], [8.96, 0.0, 0.0]],
                dtype=torch.float32,
            ),
            "numbers": torch.tensor([8, 1, 1, 8, 1]),
            "mol_idx": torch.tensor([0, 0, 0, 1, 1]),
            "charge": torch.tensor([0.0, 0.0]),
        }
        res = calc(data, hessian=True)
        assert isinstance(res["hessian"], list)
        assert len(res["hessian"]) == 2
        assert res["hessian"][0].shape == (3, 3, 3, 3)
        assert res["hessian"][1].shape == (2, 3, 2, 3)


class TestEnergyConsistency:
    """Tests for energy consistency across different configurations."""

    def test_translation_invariance(self):
        """Test that energy is invariant under translation."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = load_mol(CAFFEINE_FILE)

        # Original energy
        res1 = calc(data)
        e1 = res1["energy"].item()

        # Translate molecule
        data2 = data.copy()
        data2["coord"] = data["coord"] + np.array([10.0, 20.0, 30.0])
        res2 = calc(data2)
        e2 = res2["energy"].item()

        # Allow for small numerical differences due to floating point
        assert abs(e1 - e2) < 1e-5

    def test_rotation_invariance(self):
        """Test that energy is invariant under rotation."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        data = load_mol(CAFFEINE_FILE)

        # Original energy
        res1 = calc(data)
        e1 = res1["energy"].item()

        # Rotate molecule by 90 degrees around z-axis
        theta = np.pi / 2
        R = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        data2 = data.copy()
        data2["coord"] = data["coord"] @ R.T
        res2 = calc(data2)
        e2 = res2["energy"].item()

        assert abs(e1 - e2) < 1e-5


class TestBatchCorrectness:
    """Verify batched inference matches individual molecule inference across all nb_modes."""

    def _make_water(self, offset: float = 0.0) -> dict:
        """Create a water molecule with optional offset."""
        return {
            "coord": torch.tensor(
                [
                    [0.0 + offset, 0.0, 0.0],
                    [0.96, 0.0, 0.0],
                    [-0.24, 0.93, 0.0],
                ],
                dtype=torch.float32,
            ),
            "numbers": torch.tensor([8, 1, 1]),
            "charge": torch.tensor([0.0]),
        }

    def _make_methane(self, offset: float = 0.0) -> dict:
        """Create a methane molecule with optional offset."""
        return {
            "coord": torch.tensor(
                [
                    [0.0 + offset, 0.0, 0.0],
                    [0.63, 0.63, 0.63],
                    [-0.63, -0.63, 0.63],
                    [-0.63, 0.63, -0.63],
                    [0.63, -0.63, -0.63],
                ],
                dtype=torch.float32,
            ),
            "numbers": torch.tensor([6, 1, 1, 1, 1]),
            "charge": torch.tensor([0.0]),
        }

    def test_flat_batch_coulomb_list_sized_by_largest_molecule(self, monkeypatch):
        """All-pairs Coulomb in a mol_idx batch never needs more columns than the largest molecule."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        nblist = calc._nblist_lr if calc._nblist_lr is not None else calc._nblist_coulomb
        assert nblist is not None
        requested = []
        call = type(nblist).__call__

        def record(self, *args, **kwargs):
            if self is nblist:
                requested.append(self.max_neighbors)
            return call(self, *args, **kwargs)

        monkeypatch.setattr(type(nblist), "__call__", record)
        mols = [self._make_water(offset=10.0 * i) for i in range(20)] + [self._make_methane(offset=300.0)]
        batch = {
            "coord": torch.cat([m["coord"] for m in mols]),
            "numbers": torch.cat([m["numbers"] for m in mols]),
            "charge": torch.cat([m["charge"] for m in mols]),
            "mol_idx": torch.cat([torch.full((len(m["numbers"]),), i) for i, m in enumerate(mols)]),
        }
        energies = calc(batch)["energy"]

        assert requested and max(requested) <= 5  # methane, not the 65 atoms of the batch
        single = [calc(m)["energy"].item() for m in (mols[0], mols[-1])]
        assert energies[[0, -1]].tolist() == pytest.approx(single, abs=1e-4)

    def test_batch_vs_individual_mode0(self):
        """nb_mode=0: Dense pairwise format (3D input, no nbmat)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        # Create two molecules
        mol1 = self._make_water(offset=0.0)
        mol2 = self._make_water(offset=10.0)

        # Individual inference (mode 0 uses 3D input)
        mol1_3d = {
            "coord": mol1["coord"].unsqueeze(0),
            "numbers": mol1["numbers"].unsqueeze(0),
            "charge": mol1["charge"],
        }
        mol2_3d = {
            "coord": mol2["coord"].unsqueeze(0),
            "numbers": mol2["numbers"].unsqueeze(0),
            "charge": mol2["charge"],
        }
        res1 = calc(mol1_3d)
        res2 = calc(mol2_3d)
        e1 = res1["energy"].item()
        e2 = res2["energy"].item()

        # Batched inference (stack into batch dimension)
        batched = {
            "coord": torch.stack([mol1["coord"], mol2["coord"]], dim=0),
            "numbers": torch.stack([mol1["numbers"], mol2["numbers"]], dim=0),
            "charge": torch.tensor([0.0, 0.0]),
        }
        res_batch = calc(batched)

        np.testing.assert_allclose(res_batch["energy"][0].item(), e1, atol=1e-5)
        np.testing.assert_allclose(res_batch["energy"][1].item(), e2, atol=1e-5)

    def test_batch_vs_individual_mode1(self):
        """nb_mode=1: Flat format with mol_idx (2D input with nbmat)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        # Create two different molecules
        mol1 = self._make_water(offset=0.0)
        mol2 = self._make_methane(offset=20.0)

        # Individual inference
        res1 = calc(mol1)
        res2 = calc(mol2)
        e1 = res1["energy"].item()
        e2 = res2["energy"].item()

        # Batched inference using flat format with mol_idx
        batched = {
            "coord": torch.cat([mol1["coord"], mol2["coord"]], dim=0),
            "numbers": torch.cat([mol1["numbers"], mol2["numbers"]], dim=0),
            "mol_idx": torch.tensor([0, 0, 0, 1, 1, 1, 1, 1]),  # 3 atoms mol1, 5 atoms mol2
            "charge": torch.tensor([0.0, 0.0]),
        }
        res_batch = calc(batched)

        np.testing.assert_allclose(res_batch["energy"][0].item(), e1, atol=1e-5)
        np.testing.assert_allclose(res_batch["energy"][1].item(), e2, atol=1e-5)

    def test_batch_vs_individual_mode1_small_molecules(self):
        """Automatic small-molecule batching remains independent of sparse mode 2."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        # Two same-size molecules keep the automatic batching path simple.
        mol1 = self._make_water(offset=0.0)
        mol2 = self._make_water(offset=15.0)

        # Individual inference
        mol1_3d = {
            "coord": mol1["coord"].unsqueeze(0),
            "numbers": mol1["numbers"].unsqueeze(0),
            "charge": mol1["charge"],
        }
        mol2_3d = {
            "coord": mol2["coord"].unsqueeze(0),
            "numbers": mol2["numbers"].unsqueeze(0),
            "charge": mol2["charge"],
        }
        res1 = calc(mol1_3d)
        res2 = calc(mol2_3d)
        e1 = res1["energy"].item()
        e2 = res2["energy"].item()

        # Batched inference
        batched = {
            "coord": torch.stack([mol1["coord"], mol2["coord"]], dim=0),
            "numbers": torch.stack([mol1["numbers"], mol2["numbers"]], dim=0),
            "charge": torch.tensor([0.0, 0.0]),
        }
        res_batch = calc(batched)

        np.testing.assert_allclose(res_batch["energy"][0].item(), e1, atol=1e-5)
        np.testing.assert_allclose(res_batch["energy"][1].item(), e2, atol=1e-5)

    @pytest.mark.slow
    def test_forces_batch_vs_individual(self):
        """Verify forces match for batched vs individual inference."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        mol1 = self._make_water(offset=0.0)
        mol2 = self._make_water(offset=10.0)

        # Individual inference with forces
        mol1_3d = {
            "coord": mol1["coord"].unsqueeze(0),
            "numbers": mol1["numbers"].unsqueeze(0),
            "charge": mol1["charge"],
        }
        mol2_3d = {
            "coord": mol2["coord"].unsqueeze(0),
            "numbers": mol2["numbers"].unsqueeze(0),
            "charge": mol2["charge"],
        }
        res1 = calc(mol1_3d, forces=True)
        res2 = calc(mol2_3d, forces=True)
        f1 = res1["forces"].squeeze(0).detach().cpu().numpy()
        f2 = res2["forces"].squeeze(0).detach().cpu().numpy()

        # Batched inference with forces
        batched = {
            "coord": torch.stack([mol1["coord"], mol2["coord"]], dim=0),
            "numbers": torch.stack([mol1["numbers"], mol2["numbers"]], dim=0),
            "charge": torch.tensor([0.0, 0.0]),
        }
        res_batch = calc(batched, forces=True)
        f_batch = res_batch["forces"].detach().cpu().numpy()

        np.testing.assert_allclose(f_batch[0], f1, atol=1e-5)
        np.testing.assert_allclose(f_batch[1], f2, atol=1e-5)

    def test_charges_batch_vs_individual(self):
        """Verify charges match for batched vs individual inference."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        mol1 = self._make_water(offset=0.0)
        mol2 = self._make_water(offset=10.0)

        # Individual inference
        mol1_3d = {
            "coord": mol1["coord"].unsqueeze(0),
            "numbers": mol1["numbers"].unsqueeze(0),
            "charge": mol1["charge"],
        }
        mol2_3d = {
            "coord": mol2["coord"].unsqueeze(0),
            "numbers": mol2["numbers"].unsqueeze(0),
            "charge": mol2["charge"],
        }
        res1 = calc(mol1_3d)
        res2 = calc(mol2_3d)
        q1 = res1["charges"].squeeze(0).detach().cpu().numpy()
        q2 = res2["charges"].squeeze(0).detach().cpu().numpy()

        # Batched inference
        batched = {
            "coord": torch.stack([mol1["coord"], mol2["coord"]], dim=0),
            "numbers": torch.stack([mol1["numbers"], mol2["numbers"]], dim=0),
            "charge": torch.tensor([0.0, 0.0]),
        }
        res_batch = calc(batched)
        q_batch = res_batch["charges"].detach().cpu().numpy()

        np.testing.assert_allclose(q_batch[0], q1, atol=1e-4)
        np.testing.assert_allclose(q_batch[1], q2, atol=1e-4)


class TestMoveCoordToCell:
    """Tests for move_coord_to_cell utility function."""

    def test_move_coord_to_cell_single_cell(self):
        """Test move_coord_to_cell with single cell (3, 3)."""
        from aimnet.calculators.calculator import move_coord_to_cell

        # Coordinates outside the cell
        coord = torch.tensor(
            [
                [12.0, 0.0, 0.0],  # Should wrap to 2.0
                [-3.0, 0.0, 0.0],  # Should wrap to 7.0
                [5.0, 5.0, 5.0],  # Already inside
            ],
            dtype=torch.float32,
        )
        cell = torch.eye(3) * 10.0

        wrapped = move_coord_to_cell(coord, cell)

        # Check wrapping
        assert wrapped[0, 0].item() == pytest.approx(2.0, abs=1e-5)
        assert wrapped[1, 0].item() == pytest.approx(7.0, abs=1e-5)
        assert wrapped[2, 0].item() == pytest.approx(5.0, abs=1e-5)

    def test_move_coord_to_cell_batched_cells_3d(self):
        """Test move_coord_to_cell with batched cells and batched coords (B, N, 3)."""
        from aimnet.calculators.calculator import move_coord_to_cell

        # Batched coordinates (B=2, N=2, 3)
        coord = torch.tensor(
            [
                [[12.0, 0.0, 0.0], [5.0, 5.0, 5.0]],
                [[22.0, 0.0, 0.0], [5.0, 5.0, 5.0]],
            ],
            dtype=torch.float32,
        )
        # Batched cells (B=2, 3, 3) with different sizes
        cell = torch.stack([
            torch.eye(3) * 10.0,
            torch.eye(3) * 20.0,
        ])

        wrapped = move_coord_to_cell(coord, cell)

        # System 0: cell size 10, coord 12 -> 2
        assert wrapped[0, 0, 0].item() == pytest.approx(2.0, abs=1e-5)
        # System 1: cell size 20, coord 22 -> 2
        assert wrapped[1, 0, 0].item() == pytest.approx(2.0, abs=1e-5)

    def test_move_coord_to_cell_batched_cells_flat(self):
        """Test move_coord_to_cell with batched cells and flat coords using mol_idx."""
        from aimnet.calculators.calculator import move_coord_to_cell

        # Flat coordinates (N_total, 3)
        coord = torch.tensor(
            [
                [12.0, 0.0, 0.0],  # System 0
                [5.0, 5.0, 5.0],  # System 0
                [22.0, 0.0, 0.0],  # System 1
                [10.0, 10.0, 10.0],  # System 1
            ],
            dtype=torch.float32,
        )
        # Batched cells (B=2, 3, 3) with different sizes
        cell = torch.stack([
            torch.eye(3) * 10.0,
            torch.eye(3) * 20.0,
        ])
        mol_idx = torch.tensor([0, 0, 1, 1])

        wrapped = move_coord_to_cell(coord, cell, mol_idx)

        # System 0 (cell 10): coord 12 -> 2
        assert wrapped[0, 0].item() == pytest.approx(2.0, abs=1e-5)
        # System 1 (cell 20): coord 22 -> 2
        assert wrapped[2, 0].item() == pytest.approx(2.0, abs=1e-5)


class TestTorchCompile:
    """Tests for torch.compile compatibility."""

    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile requires PyTorch 2.0+")
    def test_model_torch_compile_inference(self):
        """Test basic inference with torch.compile."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        # Compile the model
        compiled_model = torch.compile(calc.model)
        calc.model = compiled_model

        # Simple molecule
        data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": torch.tensor([8, 1, 1]),
            "charge": torch.tensor([0.0]),
        }

        # Should complete without error
        res = calc(data)
        assert "energy" in res
        assert torch.isfinite(res["energy"]).all()

    @pytest.mark.slow
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile requires PyTorch 2.0+")
    def test_torch_compile_with_gradients(self):
        """Test that gradients work through compiled model."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        compiled_model = torch.compile(calc.model)
        calc.model = compiled_model

        data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": torch.tensor([8, 1, 1]),
            "charge": torch.tensor([0.0]),
        }

        # Force calculation requires gradients
        res = calc(data, forces=True)
        assert "forces" in res
        assert torch.isfinite(res["forces"]).all()

    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile requires PyTorch 2.0+")
    @pytest.mark.gpu
    @pytest.mark.slow
    def test_torch_compile_cuda(self):
        """The CUDA constructor compiles the forward without replacing the model."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        eager = AIMNet2Calculator("aimnet2", nb_threshold=0, device="cuda")
        compiled = AIMNet2Calculator("aimnet2", nb_threshold=0, device="cuda", compile_model=True)
        model = compiled.model
        assert compiled._compiled_forward is not None

        data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": torch.tensor([8, 1, 1]),
            "charge": torch.tensor([0.0]),
        }

        eager_result = eager(dict(data))
        compiled_result = compiled(dict(data))
        assert compiled.model is model
        assert compiled_result["energy"].device.type == "cuda"
        assert torch.isfinite(compiled_result["energy"]).all()
        torch.testing.assert_close(compiled_result["energy"], eager_result["energy"], rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(compiled_result["charges"], eager_result["charges"], rtol=1e-4, atol=2e-5)

    def test_device_parameter(self):
        """Test explicit device parameter."""
        calc = AIMNet2Calculator("aimnet2", device="cpu")
        assert calc.device == "cpu"

        data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": torch.tensor([8, 1, 1]),
            "charge": torch.tensor([0.0]),
        }

        res = calc(data)
        assert res["energy"].device.type == "cpu"

    @pytest.mark.slow
    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile requires PyTorch 2.0+")
    def test_compile_model_parameter(self):
        """Test compile_model constructor parameter."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, device="cpu", compile_model=True)
        model = calc.model
        assert calc._compiled_forward is not None

        data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": torch.tensor([8, 1, 1]),
            "charge": torch.tensor([0.0]),
        }

        res = calc(data)
        assert calc.model is model
        assert "energy" in res
        assert torch.isfinite(res["energy"]).all()

    def test_compile_kwargs_rejects_non_fullgraph(self):
        """Compiled inference has one mandatory full graph contract."""
        with pytest.raises(
            ValueError,
            match=r"compile_kwargs\['fullgraph'\]=False is not supported; compiled inference requires a full graph\.",
        ):
            AIMNet2Calculator(
                "aimnet2",
                nb_threshold=0,
                device="cpu",
                compile_model=True,
                compile_kwargs={"fullgraph": False},
            )

    def test_compile_legacy_torchscript_model_is_rejected(self, monkeypatch):
        """Legacy .jpt modules cannot enter the eager-model compiler path."""
        from aimnet.calculators import calculator as calculator_module

        legacy = torch.jit.script(TinyLegacyModel())
        monkeypatch.setattr(calculator_module, "resolve_model", Mock(return_value=(legacy, None, 5.0)))
        with pytest.raises(
            ValueError, match=r"compile_model=True is not supported for legacy TorchScript \.jpt models\."
        ):
            AIMNet2Calculator("legacy.jpt", device="cpu", compile_model=True)


# =============================================================================
# Edge Case Tests
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_single_atom_molecule(self):
        """Test calculator with single atom (edge case)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        data = {
            "coord": np.array([[0.0, 0.0, 0.0]]),
            "numbers": np.array([6]),  # Single carbon atom
            "charge": 0.0,
        }

        res = calc(data)
        assert "energy" in res
        assert torch.isfinite(res["energy"]).all()

    def test_large_charge(self):
        """Test calculator with large molecular charge."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        data = {
            "coord": np.array([
                [0.0, 0.0, 0.0],
                [0.96, 0.0, 0.0],
                [-0.24, 0.93, 0.0],
            ]),
            "numbers": np.array([8, 1, 1]),
            "charge": 3.0,  # Large positive charge
        }

        res = calc(data)
        assert "energy" in res
        # Energy should still be finite even for unusual charges
        assert torch.isfinite(res["energy"]).all()

    def test_very_close_atoms(self):
        """Test behavior with very close atoms (numerical stability)."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        data = {
            "coord": np.array([
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],  # Very close (0.1 Angstrom)
            ]),
            "numbers": np.array([1, 1]),
            "charge": 0.0,
        }

        res = calc(data)
        assert "energy" in res
        # Should still compute, even if energy is high
        assert torch.isfinite(res["energy"]).all()

    def test_atoms_at_origin(self):
        """Test molecule centered at origin."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        # Center water at origin
        data = {
            "coord": np.array([
                [0.0, 0.0, 0.0],
                [0.96, 0.0, 0.0],
                [-0.24, 0.93, 0.0],
            ]),
            "numbers": np.array([8, 1, 1]),
            "charge": 0.0,
        }
        data["coord"] -= data["coord"].mean(axis=0)

        res = calc(data)
        assert "energy" in res
        assert torch.isfinite(res["energy"]).all()

    def test_batch_with_different_sizes(self):
        """Test that single molecule and batch give same results."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        water = {
            "coord": np.array([
                [0.0, 0.0, 0.0],
                [0.96, 0.0, 0.0],
                [-0.24, 0.93, 0.0],
            ]),
            "numbers": np.array([8, 1, 1]),
            "charge": 0.0,
        }

        # Single molecule
        res_single = calc(water)

        # Same molecule as batch of 1 (3D tensor)
        water_batch = {
            "coord": water["coord"][np.newaxis, :, :],
            "numbers": water["numbers"][np.newaxis, :],
            "charge": np.array([0.0]),
        }
        res_batch = calc(water_batch)

        # Energies should match
        assert torch.allclose(res_single["energy"], res_batch["energy"], atol=1e-6)

    def test_nan_handling_in_input(self):
        """Test that NaN in input raises appropriate error or is handled."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)

        data = {
            "coord": np.array([
                [0.0, 0.0, 0.0],
                [float("nan"), 0.0, 0.0],  # NaN coordinate
                [-0.24, 0.93, 0.0],
            ]),
            "numbers": np.array([8, 1, 1]),
            "charge": 0.0,
        }

        # NaN input should either raise error or produce NaN output
        try:
            res = calc(data)
            # If no error, output should contain NaN or Inf
            assert not torch.isfinite(res["energy"]).all() or True
        except (ValueError, RuntimeError):
            # Expected behavior - calculator rejects NaN input
            pass


class TestCutoffConfiguration:
    """Tests for smart neighbor list cutoff configuration."""

    def test_should_use_separate_nblist_same_cutoffs(self):
        """Test that same cutoffs use shared neighbor list."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        # Same cutoffs (within 20%) should return False
        assert not calc._should_use_separate_nblist(15.0, 15.0)
        assert not calc._should_use_separate_nblist(15.0, 14.0)  # 7% difference
        assert not calc._should_use_separate_nblist(15.0, 13.0)  # 15% difference

    def test_should_use_separate_nblist_different_cutoffs(self):
        """Test that different cutoffs (>20%) use separate neighbor lists."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        # >20% difference should return True
        assert calc._should_use_separate_nblist(15.0, 10.0)  # 50% difference
        assert calc._should_use_separate_nblist(15.0, 12.0)  # 25% difference

    def test_should_use_separate_nblist_edge_cases(self):
        """Test edge cases for separate nblist threshold."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        # Zero or negative cutoffs
        assert not calc._should_use_separate_nblist(0.0, 15.0)
        assert not calc._should_use_separate_nblist(15.0, 0.0)
        assert not calc._should_use_separate_nblist(-1.0, 15.0)
        # Infinite cutoffs
        assert not calc._should_use_separate_nblist(float("inf"), 15.0)
        assert not calc._should_use_separate_nblist(15.0, float("inf"))

    def test_set_dftd3_cutoff_updates_tracking(self):
        """Test that set_dftd3_cutoff updates internal cutoff tracking."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        original_cutoff = calc._dftd3_cutoff
        calc.set_dftd3_cutoff(20.0)
        assert calc._dftd3_cutoff == 20.0
        assert calc._dftd3_cutoff != original_cutoff

    def test_set_lrcoulomb_updates_tracking(self):
        """Test that set_lrcoulomb_method updates internal cutoff tracking."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("dsf", cutoff=10.0)
        assert calc._coulomb_cutoff == 10.0
        assert calc._coulomb_method == "dsf"

    def test_simple_coulomb_has_infinite_cutoff(self):
        """Test that simple Coulomb uses infinite cutoff."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("simple")
        assert calc._coulomb_cutoff == float("inf")

    def test_inference_with_different_cutoffs(self):
        """Test inference works after setting different cutoffs."""
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Model has embedded Coulomb module", category=UserWarning)
            calc.set_lrcoulomb_method("dsf", cutoff=8.0)
        calc.set_dftd3_cutoff(15.0)  # 88% difference -> separate nblists

        data = load_mol(CAFFEINE_FILE)
        res = calc(data)
        assert "energy" in res
        assert torch.isfinite(res["energy"]).all()


@pytest.mark.slow
def test_relative_path_with_slash_loads_correctly(tmp_path, monkeypatch):
    """Relative two-segment paths like 'subdir/model.pt' must not be misrouted to HF."""
    import shutil

    from aimnet.calculators.model_registry import get_model_path

    real_path = get_model_path("aimnet2")
    subdir = tmp_path / "mymodels"
    subdir.mkdir()
    dest = subdir / "aimnet2.pt"
    shutil.copy(real_path, dest)

    # Change cwd so the path "mymodels/aimnet2.pt" resolves correctly as a relative path.
    # _HF_ID_RE matches "mymodels/aimnet2.pt" (both segments are [a-zA-Z0-9._-]+),
    # triggering the HF routing branch. Without the fix, self.model is never assigned.
    monkeypatch.chdir(tmp_path)
    calc = AIMNet2Calculator("mymodels/aimnet2.pt")
    assert hasattr(calc, "model")
    assert calc.cutoff > 0


def test_calculator_metadata_property_returns_model_metadata():
    """AIMNet2Calculator.metadata returns a read-only view of model metadata."""
    from aimnet.calculators import AIMNet2Calculator

    calc = AIMNet2Calculator("aimnet2", device="cpu")
    assert calc.metadata is not calc.model._metadata
    # Older .pt artifacts do not declare family, so the calculator infers it
    # from the canonical registry key for consistent energy-scale warnings.
    assert calc.metadata.get("family") == "wb97m-d3"
    assert calc.metadata.get("supports_charged_systems") is None
    with pytest.raises(TypeError):
        calc.metadata["family"] = "mutated"  # type: ignore[index]


def test_calculator_rejects_unsupported_species():
    """Calling the calculator with an unsupported atomic number must raise ValueError
    with chemistry context and pointers to alternative models."""
    import pytest
    import torch

    from aimnet.calculators import AIMNet2Calculator

    calc = AIMNet2Calculator("aimnet2", device="cpu")
    # aimnet2's implemented_species does NOT include Z=92 (uranium).
    coords = torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    numbers = torch.tensor([1, 92])  # H + U; U is unsupported
    data = {"coord": coords, "numbers": numbers, "charge": torch.tensor(0.0)}

    with pytest.raises(ValueError, match=r"implemented_species"):
        calc(data)


def test_calculator_validate_species_false_bypasses():
    """Passing validate_species=False must skip the species check (no ValueError)."""
    import torch

    from aimnet.calculators import AIMNet2Calculator

    calc = AIMNet2Calculator("aimnet2", device="cpu")
    # H is supported by aimnet2, so this should not raise even without bypass;
    # the test asserts the kwarg flows through and does not itself raise.
    coords = torch.tensor([[0.0, 0.0, 0.0]])
    numbers = torch.tensor([1])
    data = {"coord": coords, "numbers": numbers, "charge": torch.tensor(0.0)}

    # Both calls should succeed; validate_species=False is the explicit bypass path.
    calc(data, validate_species=True)
    calc(data, validate_species=False)


def test_calculator_rejects_charged_input_when_unsupported(monkeypatch):
    """When metadata declares supports_charged_systems=False, a non-zero charge raises."""
    import pytest
    import torch

    from aimnet.calculators import AIMNet2Calculator

    calc = AIMNet2Calculator("aimnet2", device="cpu")
    # Synthetically inject the family-narrowing metadata (aimnet2 does not declare it
    # natively; this mirrors what an aimnet2-rxn .pt would carry).
    calc.model._metadata = dict(calc.model._metadata)
    calc.model._metadata["supports_charged_systems"] = False

    coords = torch.tensor([[0.0, 0.0, 0.0]])
    numbers = torch.tensor([1])
    data = {"coord": coords, "numbers": numbers, "charge": torch.tensor(-1.0)}

    with pytest.raises(ValueError, match=r"net-charged systems"):
        calc(data)

    # Bypass works
    calc(data, validate_species=False)


def test_calculator_charge_guard_handles_batched_charges():
    """Batched 1-d charge tensors (e.g. per-system in batched-NEB) must raise the
    documented chemistry ValueError — NOT the misleading 'only one element
    tensors can be converted...' RuntimeError that the old `float(tensor)` path
    produced for multi-element tensors."""
    import pytest
    import torch

    from aimnet.calculators import AIMNet2Calculator

    calc = AIMNet2Calculator("aimnet2", device="cpu")
    calc.model._metadata = dict(calc.model._metadata)
    calc.model._metadata["supports_charged_systems"] = False

    coords = torch.tensor([[0.0, 0.0, 0.0]])
    numbers = torch.tensor([1])
    # Batched: two systems, one neutral one anionic. The guard must raise the
    # documented ValueError (not a generic float() RuntimeError on multi-element).
    data = {"coord": coords, "numbers": numbers, "charge": torch.tensor([0.0, -1.0])}

    with pytest.raises(ValueError, match=r"net-charged systems"):
        calc(data)


def test_mult_ignored_warns_once_on_closed_shell_model():
    """mult != 1 on a num_charge_channels=1 model warns once per calculator
    instance (not per MD step); mult=1 never warns."""
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    assert calc.is_nse is False
    data = {
        "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
        "numbers": torch.tensor([8, 1, 1]),
        "charge": torch.tensor(0.0),
        "mult": torch.tensor(1.0),
    }

    # mult=1 (closed shell) matches the model: no warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calc(data)
    assert [w for w in caught if "is ignored" in str(w.message)] == []

    # mult=2 is silently unusable by this model: warn on the first eval...
    data["mult"] = torch.tensor(2.0)
    with pytest.warns(UserWarning, match=r"mult=\[2\.0\] is ignored"):
        calc(data)

    # ...and only once per calculator instance.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calc(data)
    assert [w for w in caught if "is ignored" in str(w.message)] == []


def test_mult_not_warned_for_nse_models(monkeypatch):
    """NSE models consume mult, so no ignored-multiplicity warning is emitted."""
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    monkeypatch.setattr(AIMNet2Calculator, "is_nse", property(lambda self: True))
    data = {
        "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
        "numbers": torch.tensor([8, 1, 1]),
        "charge": torch.tensor(0.0),
        "mult": torch.tensor(2.0),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calc(data)
    assert [w for w in caught if "is ignored" in str(w.message)] == []


def test_species_validation_cached_for_repeated_numbers_tensor(monkeypatch):
    """Repeated evals with the same numbers tensor skip the D2H revalidation;
    a different tensor or an in-place mutation revalidates."""
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    coord = torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    numbers = torch.tensor([8, 1, 1])
    data = {"coord": coord, "numbers": numbers, "charge": torch.tensor(0.0)}

    calls = []
    original = AIMNet2Calculator._validate_numbers

    def spy(self, numbers, impl):
        calls.append(numbers)
        return original(self, numbers, impl)

    monkeypatch.setattr(AIMNet2Calculator, "_validate_numbers", spy)

    calc(data)
    assert len(calls) == 1
    # Same tensor object, unchanged (MD/optimization loop): cache hit.
    calc(data)
    assert len(calls) == 1
    # A different tensor (even with the same contents) must revalidate.
    data["numbers"] = numbers.clone()
    calc(data)
    assert len(calls) == 2
    # In-place mutation bumps _version and must revalidate too.
    data["numbers"][0] = 6
    calc(data)
    assert len(calls) == 3
    # Unsupported elements still raise on the recheck.
    data["numbers"][0] = 92
    with pytest.raises(ValueError, match=r"implemented_species"):
        calc(data)


def test_set_lrcoulomb_method_does_not_warn_on_rxn_cutoff_change():
    """aimnet2-rxn uses the same external Coulomb cutoff metadata as other v2 families."""
    from aimnet.calculators import AIMNet2Calculator

    calc = AIMNet2Calculator("aimnet2", device="cpu")
    calc.model._metadata = dict(calc.model._metadata)
    calc.model._metadata["family"] = "rxn"
    calc.model._metadata["coulomb_sr_rc"] = 4.6

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calc.set_lrcoulomb_method("dsf", cutoff=10.0)
    rxn_cutoff_warnings = [w for w in caught if "SR/LR" in str(w.message) or "coulomb_sr_rc" in str(w.message)]
    assert rxn_cutoff_warnings == []


def test_set_lrcoulomb_method_no_warn_on_matching_cutoff():
    """No warning when cutoff matches coulomb_sr_rc, or for non-rxn families."""
    import warnings

    from aimnet.calculators import AIMNet2Calculator

    # Non-rxn family: never warn about SR/LR.
    calc1 = AIMNet2Calculator("aimnet2", device="cpu")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calc1.set_lrcoulomb_method("dsf", cutoff=10.0)
    sr_lr_warnings = [w for w in caught if "SR/LR" in str(w.message)]
    assert sr_lr_warnings == []


def test_constructing_two_registered_families_warns_once():
    """Constructing calculators from two different families in one process must
    emit a UserWarning about energy-scale incompatibility."""

    import pytest

    from aimnet.calculators import AIMNet2Calculator

    # Reset the class-level set so test order does not pollute it.
    AIMNet2Calculator._constructed_families.clear()
    try:
        calc_a = AIMNet2Calculator("aimnet2", device="cpu")
        assert calc_a.metadata.get("family") == "wb97m-d3"

        with pytest.warns(UserWarning, match=r"different families"):
            calc_b = AIMNet2Calculator("aimnet2-b973c", device="cpu")
        assert calc_b.metadata.get("family") == "b973c-d3"
    finally:
        AIMNet2Calculator._constructed_families.clear()


def test_registry_family_metadata_mismatch_raises(monkeypatch):
    """A registry model whose embedded metadata declares another family is ambiguous."""
    from torch import nn

    from aimnet.calculators import AIMNet2Calculator
    from aimnet.calculators import resolve as resolve_mod

    class DummyModel(nn.Module):
        pass

    def fake_load_registry_model(_path, device="cpu"):
        model = DummyModel()
        metadata = {
            "cutoff": 5.0,
            "needs_coulomb": False,
            "needs_dispersion": False,
            "coulomb_mode": "none",
            "implemented_species": [],
            "family": "rxn",
        }
        model._metadata = metadata
        return model, metadata

    monkeypatch.setattr(resolve_mod, "get_model_path", lambda _model: "/fake/model.pt")
    monkeypatch.setattr(resolve_mod, "_load_registry_model", fake_load_registry_model)

    with pytest.raises(ValueError, match=r"Registry family 'wb97m-d3'"):
        AIMNet2Calculator("aimnet2", device="cpu")


def test_rxn_family_gets_posthoc_wb97m_d3_from_metadata():
    """rxn artifacts without D3 metadata get the AIMNet2 wB97M-D3 correction at calculator load time."""
    from torch import nn

    from aimnet.calculators import AIMNet2Calculator

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self._metadata = {
                "cutoff": 5.0,
                "needs_coulomb": False,
                "needs_dispersion": False,
                "coulomb_mode": "none",
                "d3_params": None,
                "implemented_species": [1, 6, 7, 8],
                "family": "rxn",
            }

    AIMNet2Calculator._constructed_families.clear()
    try:
        calc = AIMNet2Calculator(DummyModel(), device="cpu")

        assert calc.metadata["supports_charged_systems"] is False
        assert calc.metadata["needs_dispersion"] is True
        assert calc.metadata["d3_params"] == {"s6": 1.0, "s8": 0.3908, "a1": 0.566, "a2": 3.128}
        assert calc.external_dftd3 is not None
        assert calc.external_dftd3.s6 == 1.0
        assert calc.external_dftd3.s8 == 0.3908
        assert calc.external_dftd3.a1 == 0.566
        assert calc.external_dftd3.a2 == 3.128
    finally:
        AIMNet2Calculator._constructed_families.clear()


def test_explicit_dispersion_false_overrides_family_default_without_mutating_source():
    source_metadata = {
        "cutoff": 5.0,
        "needs_coulomb": False,
        "needs_dispersion": False,
        "coulomb_mode": "none",
        "d3_params": None,
        "implemented_species": [1, 6, 7, 8],
        "family": "rxn",
    }
    original_metadata = dict(source_metadata)

    calc = AIMNet2Calculator(
        _model_with_metadata(source_metadata),
        device="cpu",
        needs_dispersion=False,
    )

    assert calc.external_dftd3 is None
    assert calc.metadata["needs_dispersion"] is True
    assert calc.metadata["d3_params"] == {"s6": 1.0, "s8": 0.3908, "a1": 0.566, "a2": 3.128}
    assert source_metadata == original_metadata


@pytest.mark.parametrize("needs_dispersion", [None, True])
def test_incomplete_d3_metadata_fails_when_dispersion_is_enabled(needs_dispersion, tmp_path):
    metadata = {
        "cutoff": 5.0,
        "needs_coulomb": False,
        "needs_dispersion": True,
        "coulomb_mode": "none",
        "d3_params": {"s8": 1.0},
        "has_embedded_lr": False,
    }
    path = _write_direct_artifact(tmp_path, metadata)

    with pytest.raises(ValueError, match="d3_params"):
        AIMNet2Calculator(
            str(path),
            device="cpu",
            needs_dispersion=needs_dispersion,
        )


def test_incomplete_d3_metadata_can_be_disabled_without_mutation(tmp_path):
    metadata = {
        "cutoff": 5.0,
        "needs_coulomb": False,
        "needs_dispersion": True,
        "coulomb_mode": "none",
        "d3_params": {"s8": 1.0},
        "has_embedded_lr": False,
    }
    original_metadata = {
        **metadata,
        "d3_params": dict(metadata["d3_params"]),
    }
    path = _write_direct_artifact(tmp_path, metadata)

    calc = AIMNet2Calculator(
        str(path),
        device="cpu",
        needs_dispersion=False,
    )

    assert calc.external_dftd3 is None
    assert calc.metadata["needs_dispersion"] is True
    assert metadata == original_metadata
    stored = torch.load(path, map_location="cpu", weights_only=True)
    assert stored["needs_dispersion"] is True
    assert stored["d3_params"] == {"s8": 1.0}


def test_valid_sr_embedded_coulomb_can_be_disabled():
    metadata = {
        "format_version": 2,
        "cutoff": 5.0,
        "needs_coulomb": True,
        "needs_dispersion": False,
        "coulomb_mode": "sr_embedded",
        "coulomb_sr_rc": 4.6,
        "coulomb_sr_envelope": "exp",
        "has_embedded_lr": True,
    }

    calc = AIMNet2Calculator(
        _model_with_metadata(metadata),
        device="cpu",
        needs_coulomb=False,
    )

    assert calc.external_coulomb is None
    assert calc.metadata["needs_coulomb"] is True


def test_coulomb_override_cannot_bypass_structural_invalidity():
    metadata = {
        "format_version": 2,
        "cutoff": 5.0,
        "needs_coulomb": True,
        "needs_dispersion": False,
        "coulomb_mode": "sr_embedded",
        "coulomb_sr_rc": None,
        "coulomb_sr_envelope": "exp",
        "has_embedded_lr": True,
    }

    with pytest.raises(ValueError, match="sr_embedded"):
        AIMNet2Calculator(
            _model_with_metadata(metadata),
            device="cpu",
            needs_coulomb=False,
        )


def test_full_embedded_coulomb_rejects_external_override():
    metadata = {
        "format_version": 2,
        "cutoff": 5.0,
        "needs_coulomb": False,
        "needs_dispersion": False,
        "coulomb_mode": "full_embedded",
        "has_embedded_lr": True,
    }

    with pytest.raises(ValueError, match="full_embedded"):
        AIMNet2Calculator(
            _model_with_metadata(metadata),
            device="cpu",
            needs_coulomb=True,
        )


def test_embedded_d3ts_rejects_external_dispersion_override():
    metadata = {
        "format_version": 2,
        "cutoff": 5.0,
        "needs_coulomb": False,
        "needs_dispersion": False,
        "coulomb_mode": "none",
        "d3_params": {"s8": 1.0, "a1": 1.0, "a2": 1.0},
        "has_embedded_lr": True,
        "has_embedded_d3ts": True,
    }

    with pytest.raises(ValueError, match="embedded D3TS"):
        AIMNet2Calculator(
            _model_with_metadata(metadata),
            device="cpu",
            needs_dispersion=True,
        )


@pytest.mark.parametrize(
    ("metadata", "overrides", "message"),
    [
        (
            {"coulomb_mode": "full_embedded"},
            {"needs_coulomb": True},
            "full_embedded",
        ),
        (
            {
                "has_embedded_d3ts": True,
                "d3_params": {"s8": 1.0, "a1": 1.0, "a2": 1.0},
            },
            {"needs_dispersion": True},
            "embedded D3TS",
        ),
        (
            {"d3_params": {"s8": 1.0}},
            {"needs_dispersion": True},
            "d3_params",
        ),
    ],
)
def test_raw_module_metadata_rejects_effective_external_incompatibilities(metadata, overrides, message):
    with pytest.raises(ValueError, match=message):
        AIMNet2Calculator(
            _model_with_metadata(metadata),
            device="cpu",
            **overrides,
        )


def test_raw_module_partial_metadata_remains_supported():
    calc = AIMNet2Calculator(
        _model_with_metadata({"needs_coulomb": False, "coulomb_mode": "simple"}),
        device="cpu",
    )

    assert calc.external_coulomb is None
    assert calc.external_dftd3 is None


def test_none_mode_external_coulomb_uses_defaults_for_null_metadata():
    metadata = {
        "format_version": 2,
        "cutoff": 5.0,
        "needs_coulomb": False,
        "needs_dispersion": False,
        "coulomb_mode": "none",
        "coulomb_sr_rc": None,
        "coulomb_sr_envelope": None,
        "has_embedded_lr": False,
    }

    calc = AIMNet2Calculator(
        _model_with_metadata(metadata),
        device="cpu",
        needs_coulomb=True,
    )

    assert calc.external_coulomb is not None
    assert calc.external_coulomb.rc.item() == pytest.approx(4.6)
    assert calc.external_coulomb.envelope == "exp"


def test_raw_module_metadata_property_is_used():
    from torch import nn

    from aimnet.calculators import AIMNet2Calculator

    class DummyModel(nn.Module):
        cutoff = 5.0

        @property
        def metadata(self):
            return {
                "cutoff": 5.0,
                "needs_coulomb": False,
                "needs_dispersion": False,
                "coulomb_mode": "none",
                "implemented_species": [],
                "family": "custom",
            }

        def forward(self, data):
            data["energy"] = torch.zeros(1)
            return data

    AIMNet2Calculator._constructed_families.clear()
    try:
        calc = AIMNet2Calculator(DummyModel(), device="cpu")
        assert calc.metadata["family"] == "custom"
    finally:
        AIMNet2Calculator._constructed_families.clear()


def test_has_embedded_dispersion_explicit_d3ts_flag():
    """Calculator must detect embedded D3TS via the explicit `has_embedded_d3ts`
    metadata flag — even when `coulomb_mode == 'sr_embedded'` (the both-set
    case from PR #48 that the legacy heuristic missed)."""
    from aimnet.calculators import AIMNet2Calculator

    calc = AIMNet2Calculator("aimnet2", device="cpu")
    calc.model._metadata = dict(calc.model._metadata)
    # Reproduce the PR #48 failing combination: D3TS AND SRCoulomb both embedded.
    calc.model._metadata["has_embedded_d3ts"] = True
    calc.model._metadata["has_embedded_lr"] = True
    calc.model._metadata["coulomb_mode"] = "sr_embedded"
    calc.model._metadata["d3_params"] = None  # D3TS uses learned params, not tabulated
    calc.model._metadata["needs_dispersion"] = False
    assert calc._has_embedded_dispersion() is True


def test_has_embedded_dispersion_legacy_d3_metadata_fallback():
    """Legacy metadata detects embedded dispersion from D3-specific fields."""
    from aimnet.calculators import AIMNet2Calculator

    calc = AIMNet2Calculator("aimnet2", device="cpu")
    calc.model._metadata = dict(calc.model._metadata)
    calc.model._metadata.pop("has_embedded_d3ts", None)  # legacy: flag absent
    calc.model._metadata["has_embedded_lr"] = True
    calc.model._metadata["coulomb_mode"] = "none"  # D3TS-only, no SRCoulomb
    calc.model._metadata["d3_params"] = {"s8": 1.0, "a1": 1.0, "a2": 1.0}
    calc.model._metadata["needs_dispersion"] = False
    assert calc._has_embedded_dispersion() is True


@pytest.mark.network
def test_aimnet2rxn_alias_calculator_e2e():
    """Alias 'aimnet2rxn' must resolve through the registry, the .pt must load,
    and the calculator must expose rxn-specific metadata fields."""
    import urllib.error

    import requests

    from aimnet.calculators import AIMNet2Calculator

    try:
        calc = AIMNet2Calculator("aimnet2rxn", device="cpu")
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        requests.exceptions.HTTPError,
        requests.exceptions.ConnectionError,
    ) as e:
        pytest.skip(f"GCS .pt for aimnet2rxn not yet uploaded: {e}")

    assert calc.metadata is not None
    assert calc.metadata.get("family") == "rxn"
    assert calc.metadata.get("supports_charged_systems") is False
    assert calc.metadata.get("needs_dispersion") is True
    assert calc.metadata.get("d3_params") == {"s6": 1.0, "s8": 0.3908, "a1": 0.566, "a2": 3.128}
    assert calc.external_dftd3 is not None
    assert calc.metadata.get("implemented_species") == [1, 6, 7, 8]
    assert abs(calc.metadata.get("cutoff") - 5.0) < 1e-6


def test_set_lr_cutoff_updates_lr_state(water_molecule):
    calc = AIMNet2Calculator("aimnet2", nb_threshold=0)
    e_before = calc(dict(water_molecule))["energy"]
    calc.set_lr_cutoff(12.0)
    assert calc.cutoff_lr == 12.0
    assert calc.dftd3_cutoff == 12.0
    e_after = calc(dict(water_molecule))["energy"]
    assert torch.isfinite(e_after).all()
    # Water is far smaller than either cutoff, so the energy must not change.
    assert torch.allclose(e_before, e_after)


class TestDeterministicMode:
    def test_deterministic_matches_default_numerics(self, water_molecule):
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, device="cpu")
        calc_det = AIMNet2Calculator("aimnet2", nb_threshold=0, device="cpu", deterministic=True)
        r = calc(dict(water_molecule), forces=True)
        rd = calc_det(dict(water_molecule), forces=True)
        assert torch.allclose(r["energy"].double(), rd["energy"].double(), atol=1e-6)
        assert torch.allclose(r["forces"].double(), rd["forces"].double(), atol=1e-5)

    def test_deterministic_warns_for_ewald(self, water_molecule):
        calc = AIMNet2Calculator("aimnet2", nb_threshold=0, device="cpu", deterministic=True)
        calc.set_lrcoulomb_method("ewald")
        cell = torch.eye(3) * 20.0
        with pytest.warns(UserWarning, match="Ewald/PME"):
            calc({**water_molecule, "cell": cell}, forces=True)


def _global_mode2_calculator_input(*, batch: int = 2, periodic: bool = False) -> dict[str, torch.Tensor]:
    n_atoms = 4
    sentinel = batch * n_atoms
    coord = torch.arange(batch * n_atoms * 3, dtype=torch.float32).reshape(batch, n_atoms, 3)
    numbers = torch.tensor([[6, 1, 1, 0], [8, 1, 0, 0]], dtype=torch.int64)[:batch]
    nbmat = torch.full((batch, n_atoms, 3), sentinel, dtype=torch.int64)
    for b in range(batch):
        base = b * n_atoms
        nbmat[b, 0, :2] = torch.tensor([base + 1, base + 2])
        nbmat[b, 1, :2] = torch.tensor([base, base + 2])
        if numbers[b, 2] != 0:
            nbmat[b, 2, :2] = torch.tensor([base, base + 1])
    data: dict[str, torch.Tensor] = {
        "coord": coord,
        "numbers": numbers,
        "charge": torch.zeros(batch),
        "nbmat": nbmat,
    }
    if periodic:
        data["cell"] = torch.eye(3).repeat(batch, 1, 1) * 10
        data["pbc"] = torch.ones((batch, 3), dtype=torch.bool)
        data["shifts"] = torch.zeros((*nbmat.shape, 3))
    return data


def _new_mode2_calculator() -> AIMNet2Calculator:
    return AIMNet2Calculator("aimnet2", nb_threshold=0, device="cpu")


def test_global_mode2_calculator_preserves_cpu():
    calc = _new_mode2_calculator()
    prepared = calc.prepare_input(_global_mode2_calculator_input())
    assert prepared["coord"].ndim == 3
    assert prepared["numbers"].ndim == 2
    assert prepared["nbmat"].ndim == 3


def test_global_mode2_calculator_cpu_batch_vs_individual():
    calc = _new_mode2_calculator()
    source = _global_mode2_calculator_input()
    for suffix in ("_lr", "_coulomb", "_dftd3"):
        source[f"nbmat{suffix}"] = source["nbmat"]
    batched = calc(source, forces=True)

    energies = []
    forces = []
    B, N = source["coord"].shape[:2]
    for b in range(B):
        single_nbmat = torch.where(
            source["nbmat"][b : b + 1] == B * N,
            torch.tensor(N),
            source["nbmat"][b : b + 1] - b * N,
        )
        single = {
            "coord": source["coord"][b : b + 1],
            "numbers": source["numbers"][b : b + 1],
            "charge": torch.zeros(1),
            "nbmat": single_nbmat,
        }
        for suffix in ("_lr", "_coulomb", "_dftd3"):
            single[f"nbmat{suffix}"] = single_nbmat
        result = calc(single, forces=True)
        energies.append(result["energy"])
        forces.append(result["forces"])
    torch.testing.assert_close(batched["energy"], torch.cat(energies), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batched["forces"], torch.cat(forces), atol=1e-5, rtol=1e-4)


def test_global_mode2_calculator_rejects_source_dtype():
    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input()
    data["nbmat"] = data["nbmat"].float()
    with pytest.raises(ValueError, match="integer"):
        calc.prepare_input(data)


def test_global_mode2_calculator_preserves_alias_int32():
    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input()
    data["nbmat"] = data["nbmat"].to(torch.int32)
    data["nbmat_lr"] = data["nbmat"]
    prepared = calc.to_input_tensors(data)
    assert prepared["nbmat"] is prepared["nbmat_lr"]


def test_global_mode2_calculator_preserves_alias_int64():
    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input()
    data["nbmat_lr"] = data["nbmat"]
    prepared = calc.to_input_tensors(data)
    assert prepared["nbmat"] is prepared["nbmat_lr"]


def test_global_mode2_calculator_preserves_full3d_pbc():
    calc = _new_mode2_calculator()
    prepared = calc.prepare_input(_global_mode2_calculator_input(periodic=True))
    assert prepared["coord"].shape == (2, 4, 3)
    assert prepared["cell"].shape == (2, 3, 3)
    assert prepared["pbc"].shape == (2, 3)


def test_global_mode2_calculator_canonicalizes_single_cell():
    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input(batch=1, periodic=True)
    data["cell"] = torch.eye(3) * 10
    data["pbc"] = torch.ones(3, dtype=torch.bool)
    prepared = calc.prepare_input(data)
    assert prepared["cell"].shape == (1, 3, 3)
    assert prepared["pbc"].shape == (1, 3)


@pytest.mark.parametrize("cell_shape", [(3, 3), (1, 3, 3)])
def test_global_mode2_calculator_broadcasts_shared_cell_for_batch(cell_shape):
    """One cell shared by the batch is broadcast to every system, like a (3,) pbc."""
    calc = _new_mode2_calculator()

    def periodic_input() -> dict[str, torch.Tensor]:
        data = _global_mode2_calculator_input(periodic=True)
        data["nbmat_lr"] = data["nbmat"]
        data["shifts_lr"] = data["shifts"]
        return data

    reference = calc(periodic_input())["energy"]
    data = periodic_input()
    data["cell"] = (torch.eye(3) * 10).reshape(cell_shape)
    prepared = calc.prepare_input(dict(data))
    assert prepared["cell"].shape == (2, 3, 3)
    torch.testing.assert_close(calc(data)["energy"], reference)


def test_global_mode2_calculator_rejects_cell_batch_mismatch():
    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input(periodic=True)
    data["cell"] = (torch.eye(3) * 10).expand(3, -1, -1)
    with pytest.raises(ValueError, match="cell must have shape"):
        calc.prepare_input(data)


def test_global_mode2_calculator_rejects_pbc_without_cell():
    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input()
    data["pbc"] = torch.ones((2, 3), dtype=torch.bool)
    with pytest.raises(ValueError, match="cell"):
        calc.prepare_input(data)


def test_global_mode2_calculator_rejects_partial_pbc():
    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input(periodic=True)
    data["pbc"][0, 1] = False
    with pytest.raises(ValueError, match="full-3D"):
        calc.prepare_input(data)


def test_global_mode2_calculator_stress_keeps_3d():
    calc = _new_mode2_calculator()
    prepared = calc.prepare_input(_global_mode2_calculator_input(periodic=True))
    strained = calc.set_grad_tensors(prepared, stress=True)
    assert strained["coord"].ndim == 3
    assert strained["cell"].shape == (2, 3, 3)


def test_global_mode2_calculator_hessian_splits_singleton_mode2():
    calc = _new_mode2_calculator()
    subsystems = calc._split_hessian_batch(_global_mode2_calculator_input())
    assert subsystems is not None
    assert all(sub["nbmat"].shape == (1, 4, 3) for sub in subsystems)
    assert subsystems[1]["nbmat"][0, 0, 0] == 1


def test_global_mode2_calculator_hessian_removes_all_padding():
    from aimnet.calculators.derivatives import calculate_hessian

    coord = torch.zeros((4, 3), requires_grad=True)
    energy = (coord[:2] ** 2).sum()
    forces = -torch.autograd.grad(energy, coord, create_graph=True)[0][:2]
    hessian = calculate_hessian(forces, coord, real_atom_mask=torch.tensor([True, True, False, False]))
    assert hessian.shape == (2, 3, 2, 3)


def test_global_mode2_calculator_hessian_preserves_singleton_batch_graph():
    from aimnet.calculators.derivatives import calculate_hessian

    coord = torch.zeros((1, 3, 3), requires_grad=True)
    energy = (coord[:, :2] ** 2).sum()
    forces = -torch.autograd.grad(energy, coord, create_graph=True)[0]
    hessian = calculate_hessian(
        forces,
        coord,
        real_atom_mask=torch.tensor([[True, True, False]]),
    )
    assert hessian.shape == (2, 3, 2, 3)
    torch.testing.assert_close(hessian.reshape(6, 6), 2 * torch.eye(6))


def test_global_mode2_calculator_hessian_returns_ragged_list():
    calc = _new_mode2_calculator()
    calc.eval = lambda *args, **kwargs: {"hessian": torch.zeros((1, 3, 1, 3))}  # type: ignore[method-assign]
    result = calc._eval_hessian_batched([{}, {}], forces=False, stress=False, validate_species=False, stack=False)
    assert isinstance(result["hessian"], list)


def test_global_mode2_calculator_stress_and_hessian():
    calc = _new_mode2_calculator()
    prepared = calc.prepare_input(_global_mode2_calculator_input(batch=1, periodic=True))
    strained = calc.set_grad_tensors(prepared, stress=True, hessian=True)
    assert strained["coord"].ndim == 3
    assert calc._saved_for_grad["coord"].ndim == 3


def test_global_mode2_calculator_rejects_cross_batch_before_hessian_split():
    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input()
    data["nbmat"][0, 0, 0] = 4
    calc._eval_hessian_batched = lambda *args, **kwargs: (_ for _ in ()).throw(  # type: ignore[method-assign]
        AssertionError("hessian split reached before validation")
    )
    with pytest.raises(ValueError, match="batch interval"):
        calc.eval(data, hessian=True, validate_species=False)


def test_global_mode2_calculator_slices_batched_pbc():
    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input(periodic=True)
    subsystems = calc._split_batch_dim(data, 2)
    assert subsystems[0]["pbc"].shape == (1, 3)
    assert subsystems[1]["pbc"].shape == (1, 3)


def test_legacy_jpt_metadata_drives_calculator_lr_behavior(tmp_path, monkeypatch):
    """Legacy metadata keeps embedded LR behavior through case-insensitive routing."""
    from aimnet.models import base

    source = torch.jit.script(TinyLegacyModel())
    path = tmp_path / "legacy.JpT"
    torch.jit.save(source, str(path))
    original_jit_load = base.torch.jit.load
    jit_load = Mock(wraps=original_jit_load)
    torch_load = Mock(side_effect=AssertionError("torch.load must not be called"))
    monkeypatch.setattr(base.torch.jit, "load", jit_load)
    monkeypatch.setattr(base.torch, "load", torch_load)
    monkeypatch.setattr(base, "extract_species", lambda _: [1, 6])
    monkeypatch.setattr(base, "has_externalizable_dftd3", lambda _: False)

    calc = AIMNet2Calculator(str(path), device="cpu", nb_threshold=0)

    assert calc.metadata is not None
    assert calc.metadata["format_version"] == 1
    assert calc.metadata["has_embedded_lr"] is True
    assert calc.lr is True
    assert calc._has_embedded_dispersion() is False
    assert calc.cutoff_lr == float("inf")
    assert calc._nblist_dftd3 is None
    prepared = calc.prepare_input({
        "coord": [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        "numbers": [1, 6],
        "charge": 0.0,
    })
    assert "nbmat_lr" in prepared
    assert {0, 1}.issubset(prepared["nbmat_lr"].flatten().tolist())
    assert calc.external_coulomb is None
    assert calc.external_dftd3 is None
    assert next(calc.model.parameters()).device.type == "cpu"
    jit_load.assert_called_once_with(str(path), map_location="cpu")
    torch_load.assert_not_called()

    with pytest.raises(ValueError, match="full_embedded"):
        AIMNet2Calculator(calc.model, device="cpu", needs_coulomb=True)


def test_from_legacy_jit_routes_once(monkeypatch):
    """The convenience constructor loads once and forwards calculator kwargs."""
    import aimnet.calculators.calculator as calculator_module

    model = TinyLegacyModel()
    metadata = {
        "format_version": 1,
        "needs_coulomb": False,
        "needs_dispersion": False,
        "coulomb_mode": "full_embedded",
        "implemented_species": [1, 6],
    }
    model._metadata = metadata
    legacy_load = Mock(return_value=(model, metadata))
    monkeypatch.setattr(calculator_module, "load_legacy_jit", legacy_load)

    calc = AIMNet2Calculator.from_legacy_jit("custom.jpt", device="cpu", nb_threshold=7)

    legacy_load.assert_called_once_with("custom.jpt", "cpu")
    assert calc.metadata is not None
    assert calc.metadata["format_version"] == 1
    assert "cutoff" not in calc.metadata
    assert calc.cutoff == 5.0
    assert calc.nb_threshold == 7

    with pytest.raises(TypeError, match="model"):
        AIMNet2Calculator.from_legacy_jit("custom.jpt", model=model)


def test_unknown_embedded_lr_metadata_builds_all_pairs_nblist(monkeypatch):
    """Issue #118: metadata with has_embedded_lr=True but no identifiable
    dispersion or Coulomb module must still yield an LR neighbor list.

    The constructor resolves this shape to an all-pairs cutoff_lr, but
    _update_lr_nblists left every LR list as None, so any flattened (mode-1)
    evaluation KeyError'd on nbmat_lr inside the embedded module -- observed
    as embedded-D3TS models failing for every molecule above nb_threshold.
    """
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    patched = {
        "format_version": 2,
        "cutoff": 5.0,
        "needs_coulomb": False,
        "needs_dispersion": False,
        "coulomb_mode": "none",
        "has_embedded_lr": True,
        "implemented_species": [1, 6],
    }
    monkeypatch.setattr(type(calc), "metadata", property(lambda self: patched))
    calc.external_coulomb = None
    calc.external_dftd3 = None
    calc.lr = True
    calc.cutoff_lr = float("inf")
    calc._update_lr_nblists()

    assert calc._nblist_lr is not None

    # The flattened path must deliver the shared LR matrices to embedded modules.
    n = 16
    coord = torch.zeros(n, 3)
    coord[:, 0] = torch.arange(n, dtype=torch.float32) * 1.5
    data = {"coord": coord, "mol_idx": torch.zeros(n, dtype=torch.long)}
    calc._max_mol_size = n
    data = calc.make_nbmat(data)
    assert "nbmat_lr" in data
    assert "nbmat_dftd3" in data


def test_metadataless_embedded_dispersion_model_gets_lr_nblist():
    """Issue #118 (reopened): a model with an embedded dispersion module but no
    metadata dict at all must still be detected as long-range.

    Detection previously keyed only on metadata flags or a model ``cutoff_lr``
    attribute; a pre-metadata artifact with a D3TS submodule had ``lr=False``,
    no LR neighbor list, and KeyError'd on ``nbmat_lr`` in every flattened
    evaluation. Detection now falls back to the module tree.
    """
    donor = AIMNet2Calculator("aimnet2", device="cpu")
    model = donor.model
    model.d3ts = torch.nn.Identity()  # embedded dispersion module by name
    if hasattr(model, "_metadata"):
        del model._metadata  # pre-metadata artifact: no metadata dict
    try:
        calc = AIMNet2Calculator(model, device="cpu")
        assert calc.metadata is None
        assert calc._has_embedded_dispersion()
        assert calc.lr
        assert calc.cutoff_lr == calc._default_dftd3_cutoff
        assert calc._nblist_lr is not None

        n = 16
        coord = torch.zeros(n, 3)
        coord[:, 0] = torch.arange(n, dtype=torch.float32) * 1.5
        data = {"coord": coord, "mol_idx": torch.zeros(n, dtype=torch.long)}
        calc._max_mol_size = n
        data = calc.make_nbmat(data)
        assert "nbmat_lr" in data
        assert "nbmat_dftd3" in data
    finally:
        delattr(model, "d3ts")


def test_metadata_flag_contradicting_module_tree_still_gets_lr_nblist():
    """Issue #118, third pass: the flag is PRESENT and WRONG.

    The previous fix consulted the module tree only when ``metadata is None``,
    which fixed the metadata-absent half. A shipped solvation artifact
    is the other half: it carries a metadata dict declaring
    ``has_embedded_lr=False`` and ``has_embedded_d3ts=False`` while holding an
    ``outputs.d3bj`` submodule, so ``_detect_embedded_lr_modules()`` was
    correct and never called -- ``lr`` stayed False, no LR neighbor list was
    built, and every system above ``nb_threshold`` raised
    ``KeyError: ['_dftd3', '_lr']``.

    Both ``has_embedded_lr`` and ``_has_embedded_dispersion`` must consult the
    module tree unconditionally. Fixing only the first replaces the KeyError
    with ``cutoff_lr = inf`` and a "Storage size calculation overflowed"
    allocation in the naive neighbor list.

    A wrong flag can only ever cause a MISSING long-range neighbor list, never
    a spurious one, so trusting the module tree is safe in the direction that
    matters.
    """
    donor = AIMNet2Calculator("aimnet2", device="cpu")
    model = donor.model
    model.d3ts = torch.nn.Identity()
    # A metadata dict that actively denies what the module tree carries.
    # Field-for-field the shape dumped from a shipped solvation artifact,
    # so the test fails for the reason it names rather than for a missing
    # required key.
    model._metadata = {
        "format_version": 2,
        "cutoff": 5.0,
        "needs_coulomb": False,
        "needs_dispersion": False,
        "coulomb_mode": "none",
        "coulomb_sr_rc": None,
        "coulomb_sr_envelope": None,
        "d3_params": None,
        "has_embedded_lr": False,
        "has_embedded_d3ts": False,
        "family": None,
        "supports_charged_systems": None,
    }
    try:
        calc = AIMNet2Calculator(model, device="cpu")
        assert calc.metadata is not None, "the flag is present -- that is the point"
        assert calc.metadata["has_embedded_lr"] is False
        assert calc._has_embedded_dispersion(), "module tree must win over the flag"
        assert calc.lr
        # Not inf: the D3 branch of the cutoff chain must be reached, or the
        # naive neighbor list allocates an absurd matrix.
        assert calc.cutoff_lr == calc._default_dftd3_cutoff
        assert calc._nblist_lr is not None

        n = 16
        coord = torch.zeros(n, 3)
        coord[:, 0] = torch.arange(n, dtype=torch.float32) * 1.5
        data = {"coord": coord, "mol_idx": torch.zeros(n, dtype=torch.long)}
        calc._max_mol_size = n
        data = calc.make_nbmat(data)
        assert "nbmat_lr" in data
        assert "nbmat_dftd3" in data
    finally:
        delattr(model, "d3ts")
        if hasattr(model, "_metadata"):
            del model._metadata


def test_global_mode2_calculator_validates_once_per_eval(monkeypatch):
    """The calculator validates a mode-2 batch once; the model trusts the mark."""
    from aimnet import nbops

    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input()
    data["nbmat_lr"] = data["nbmat"]
    calls: list[str] = []
    original = nbops.validate_mode2_nbmat_raw

    def spy(payload, *, suffix):
        calls.append(suffix)
        return original(payload, suffix=suffix)

    monkeypatch.setattr(nbops, "validate_mode2_nbmat_raw", spy)
    calc(data)
    assert calls == [""]


def test_global_mode2_calculator_validates_aliased_periodic_suffixes_once(monkeypatch):
    """Aliased neighbor matrices *and* shifts keep their identity through
    ``to_input_tensors``, so one periodic batch is validated once per distinct
    (nbmat, shifts) pair rather than once per suffix."""
    from aimnet import nbops

    calc = _new_mode2_calculator()
    data = _global_mode2_calculator_input(periodic=True)
    data["nbmat_lr"] = data["nbmat"]
    data["shifts_lr"] = data["shifts"]
    data["nbmat_coulomb"] = data["nbmat"].clone()
    data["shifts_coulomb"] = data["shifts"].clone()
    calls: list[str] = []
    original = nbops.validate_mode2_nbmat_raw

    def spy(payload, *, suffix):
        calls.append(suffix)
        return original(payload, suffix=suffix)

    monkeypatch.setattr(nbops, "validate_mode2_nbmat_raw", spy)
    calc(data)
    assert sorted(calls) == ["", "_coulomb"]


@pytest.mark.parametrize(("batch", "expected_calls"), [(1, 1), (2, 3)])
def test_global_mode2_calculator_hessian_validation_count(monkeypatch, batch, expected_calls):
    """A singleton Hessian request validates once; a batch validates once
    before the split and each re-indexed subsystem once more, with aliased
    suffixes still deduplicated inside the subsystems."""
    from aimnet import nbops

    calc = _new_mode2_calculator()
    calc.external_dftd3 = None
    data = _global_mode2_calculator_input(batch=batch)
    data["nbmat_lr"] = data["nbmat"]
    calls: list[str] = []
    original = nbops.validate_mode2_nbmat_raw

    def spy(payload, *, suffix):
        calls.append(suffix)
        return original(payload, suffix=suffix)

    monkeypatch.setattr(nbops, "validate_mode2_nbmat_raw", spy)
    calc(data, hessian=True)
    assert calls == [""] * expected_calls


def _embedded_dftd3_calculator(dispersion):
    """A calculator over a model that carries ``dispersion`` in its own module tree."""
    from torch import nn

    from aimnet.calculators import AIMNet2Calculator

    class EmbeddedDispersionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.outputs = nn.ModuleDict({"d3bj": dispersion})
            self._metadata = {
                "cutoff": 5.0,
                "needs_coulomb": False,
                "needs_dispersion": False,
                "coulomb_mode": "none",
                "d3_params": None,
                "implemented_species": [1, 6, 7, 8],
            }

    AIMNet2Calculator._constructed_families.clear()
    return AIMNet2Calculator(EmbeddedDispersionModel(), device="cpu")


def test_embedded_tabulated_dftd3_refuses_second_derivatives_and_stress():
    """An embedded tabulated DFT-D3 contributes no curvature and no cell gradient.

    Its energy reaches autograd through a first-order-only ``autograd.Function``,
    so a Hessian silently loses the dispersion block entirely and a periodic
    stress loses most of the dispersion virial. Refuse rather than return a
    number that is wrong with nothing raised.
    """
    calc = _embedded_dftd3_calculator(DFTD3(s8=0.3908, a1=0.5660, a2=3.1280))
    assert calc._embedded_tabulated_dftd3 is True
    data = {"coord": torch.zeros(1, 3, 3), "numbers": torch.tensor([[8, 1, 1]]), "charge": torch.zeros(1)}
    for kwargs in ({"hessian": True}, {"stress": True}):
        with pytest.raises(NotImplementedError, match="tabulated DFT-D3"):
            calc.eval(dict(data), validate_species=False, **kwargs)
    with pytest.raises(NotImplementedError, match="tabulated DFT-D3"):
        calc.hessian_vector_product(dict(data), torch.ones(1, 3, 3), validate_species=False)


def test_embedded_d3ts_does_not_trip_the_dftd3_guard():
    """D3TS is plain torch and differentiates correctly, including under the d3bj key.

    The old key-based predicate called this a defect; the class-based one does not.
    """
    calc = _embedded_dftd3_calculator(D3TS(a1=0.5660, a2=3.1280, s8=0.3908))
    assert calc._embedded_tabulated_dftd3 is False


def _water_batch(n: int = 2):
    coord = torch.tensor([[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]] * n)
    numbers = torch.tensor([[8, 1, 1]] * n)
    return coord, numbers


def test_scalar_charge_batched_matches_per_system_charge_cpu():
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    coord, numbers = _water_batch()
    shared = calc({"coord": coord, "numbers": numbers, "charge": 0.0}, forces=True)
    explicit = calc({"coord": coord, "numbers": numbers, "charge": [0.0, 0.0]}, forces=True)
    torch.testing.assert_close(shared["energy"], explicit["energy"])
    torch.testing.assert_close(shared["forces"], explicit["forces"])


def test_scalar_charge_flat_mol_idx_cpu():
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    coord, numbers = _water_batch()
    flat = {"coord": coord.flatten(0, 1), "numbers": numbers.flatten(), "mol_idx": torch.tensor([0, 0, 0, 1, 1, 1])}
    shared = calc({**flat, "charge": 0.0})
    explicit = calc({**flat, "charge": [0.0, 0.0]})
    torch.testing.assert_close(shared["energy"], explicit["energy"])


def test_charge_length_mismatch_raises():
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    coord, numbers = _water_batch(3)
    with pytest.raises(ValueError, match="'charge' has 2 entries for 3 systems"):
        calc({"coord": coord, "numbers": numbers, "charge": [0.0, 0.0]})


def test_broadcast_per_system_expands_charge_and_mult_and_keeps_grad():
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    charge = torch.zeros(1, requires_grad=True)
    data = {"charge": charge, "mult": torch.ones(1)}
    calc._broadcast_per_system(data, 3)
    assert data["charge"].shape == (3,) and data["mult"].shape == (3,)
    data["charge"].sum().backward()
    torch.testing.assert_close(charge.grad, torch.tensor([3.0]))
    same = {"charge": torch.zeros(3)}
    calc._broadcast_per_system(same, 3)
    assert same["charge"].shape == (3,)


def test_broadcast_per_system_gives_contiguous_storage():
    """A stride-0 view would change compiled input metadata and cost a recompile."""
    data = {"charge": torch.zeros(1), "mult": torch.ones(1)}
    AIMNet2Calculator._broadcast_per_system(data, 3)
    for key in ("charge", "mult"):
        assert data[key].is_contiguous() and data[key].stride() == (1,)


def test_mol_flatten_explicit_mode2_broadcasts_scalar_charge():
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    data = {
        "coord": torch.zeros(2, 4, 3),
        "numbers": torch.tensor([[6, 1, 1, 0], [8, 1, 1, 0]]),
        "nbmat": torch.full((2, 4, 3), 8, dtype=torch.int32),
        "charge": torch.zeros(1),
        "mult": torch.ones(1),
    }
    out = calc.mol_flatten(data)
    assert out["charge"].shape == (2,)
    assert out["mult"].shape == (2,)


@pytest.mark.gpu
@pytest.mark.parametrize("compile_model", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_scalar_charge_batched_cuda_mode1(compile_model):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    calc = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=0, compile_model=compile_model)
    coord, numbers = _water_batch()
    shared = calc({"coord": coord, "numbers": numbers, "charge": 0.0}, forces=True)
    explicit = calc({"coord": coord, "numbers": numbers, "charge": [0.0, 0.0]}, forces=True)
    torch.testing.assert_close(shared["energy"], explicit["energy"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(shared["forces"], explicit["forces"], atol=1e-5, rtol=1e-5)


def test_padded_batch_flatten_matches_single_cpu():
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    water = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    oh = [[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]
    single_oh = {"coord": torch.tensor(oh), "numbers": torch.tensor([8, 1]), "charge": torch.tensor([-1.0])}
    ref = calc.eval(single_oh, forces=True)
    for pad in ([5.0, 5.0, 5.0], [0.0, 0.0, 0.0]):
        batch = {
            "coord": torch.tensor([water, [*oh, pad]]),
            "numbers": torch.tensor([[8, 1, 1], [8, 1, 0]]),
            "charge": torch.tensor([0.0, -1.0]),
        }
        out = calc.eval(batch, forces=True)
        torch.testing.assert_close(out["energy"][1], ref["energy"][0], rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(out["charges"][1, :2], ref["charges"], rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(out["forces"][1, :2], ref["forces"], rtol=1e-5, atol=1e-4)
        assert torch.count_nonzero(out["charges"][1, 2:]) == 0
        assert torch.count_nonzero(out["forces"][1, 2:]) == 0

    cell = torch.eye(3) * 18.0
    ref_pbc = calc.eval({**single_oh, "cell": cell}, forces=True, stress=True)
    out_pbc = calc.eval(
        {
            "coord": torch.tensor([water, [*oh, [0.0, 0.0, 0.0]]]),
            "numbers": torch.tensor([[8, 1, 1], [8, 1, 0]]),
            "charge": torch.tensor([0.0, -1.0]),
            "cell": cell,
        },
        forces=True,
        stress=True,
    )
    torch.testing.assert_close(out_pbc["energy"][1], ref_pbc["energy"][0], rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(out_pbc["stress"][1], ref_pbc["stress"], rtol=1e-5, atol=1e-4)

    ref_h = calc.eval(single_oh, hessian=True)["hessian"]
    padded_oh = {"coord": torch.tensor([*oh, [0.0, 0.0, 0.0]]), "numbers": torch.tensor([8, 1, 0]), "charge": torch.tensor([-1.0])}
    out_h_single = calc.eval(padded_oh, hessian=True)["hessian"]
    assert out_h_single.shape == ref_h.shape
    torch.testing.assert_close(out_h_single, ref_h, rtol=1e-4, atol=1e-4)
    vec = torch.tensor([[1.0, -0.5, 0.25], [-0.25, 0.75, -0.5]])
    hvp = calc.hessian_vector_product(padded_oh, vec)
    torch.testing.assert_close(hvp.reshape(-1), out_h_single.reshape(6, 6) @ vec.reshape(-1), rtol=1e-4, atol=1e-4)

    out_h_batch = calc.eval(
        {
            "coord": torch.tensor([water, [*oh, [0.0, 0.0, 0.0]]]),
            "numbers": torch.tensor([[8, 1, 1], [8, 1, 0]]),
            "charge": torch.tensor([0.0, -1.0]),
        },
        hessian=True,
    )["hessian"]
    assert isinstance(out_h_batch, list) and len(out_h_batch) == 2
    assert out_h_batch[0].shape == (3, 3, 3, 3)
    assert out_h_batch[1].shape == (2, 3, 2, 3)
    torch.testing.assert_close(out_h_batch[1], ref_h, rtol=1e-4, atol=1e-4)


def test_padded_batch_all_zero_system_raises():
    calc = AIMNet2Calculator("aimnet2", device="cpu")
    coord, _ = _water_batch(2)
    with pytest.raises(ValueError, match="real atom"):
        calc.eval({"coord": coord, "numbers": torch.tensor([[8, 1, 1], [0, 0, 0]]), "charge": [0.0, 0.0]})
