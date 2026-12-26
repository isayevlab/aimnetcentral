import os

import numpy as np
import pytest
import torch
from conftest import add_dftd3_keys, temp_file
from torch import nn

from aimnet.calculators.model_registry import get_model_path
from aimnet.config import build_module
from aimnet.models.base import load_model
from aimnet.modules.core import Forces

pytestmark = pytest.mark.weights

aimnet2_d3_def = os.path.join(os.path.dirname(__file__), "..", "aimnet", "models", "aimnet2_dftd3_wb97m.yaml")
model_defs = [aimnet2_d3_def]


def build_model(model_def):
    assert os.path.exists(model_def), f"Model definition file not found: {model_def}."
    model = build_module(model_def)
    assert isinstance(model, nn.Module), "The model is not an instance of AIMNet2."
    return model


def test_validate_state_dict_keys_ignores_legacy_dipole_mass_buffers():
    """Old artifacts can contain dipole/quadrupole mass buffers without those heads."""
    from aimnet.models.utils import validate_state_dict_keys

    real_missing, real_unexpected = validate_state_dict_keys(
        [],
        [
            "outputs.dipole.mass",
            "outputs.quadrupole.mass",
            "outputs.energy_mlp.mlp.0.weight",
        ],
    )

    assert real_missing == []
    assert real_unexpected == ["outputs.energy_mlp.mlp.0.weight"]


@pytest.mark.slow
@pytest.mark.parametrize("model_def", model_defs)
def test_model_from_yaml(model_def):
    build_model(model_def)


@pytest.mark.slow
@pytest.mark.ase
def test_aimnet2():
    """Test building model from YAML and loading weights from zoo model.

    The YAML config (aimnet2_dftd3_wb97m.yaml) builds a model with embedded
    D3TS dispersion and SRCoulomb. We load weights from the zoo model and
    verify inference matches reference values.

    Note: We do NOT apply external modules here because the YAML-built model
    already has D3TS and SRCoulomb embedded in its architecture.
    """
    pytest.importorskip("ase", reason="ASE not installed. Install with: pip install aimnet[ase]")
    import ase.io

    model = build_model(aimnet2_d3_def)
    model.outputs.atomic_shift.shifts.double()

    # Use load_model() instead of torch.jit.load() for v2 format support
    model_from_zoo, _ = load_model(get_model_path("aimnet2"), device="cpu")
    model.load_state_dict(model_from_zoo.state_dict(), strict=False)
    model = Forces(model)

    # Load caffeine with stored reference values (energy, forces, charges in extxyz)
    atoms = ase.io.read(os.path.join(os.path.dirname(__file__), "data", "caffeine.xyz"), format="extxyz")
    ref_e = atoms.get_potential_energy()
    ref_f = atoms.get_forces()
    # ASE stores charges from extxyz in calculator results, not atoms.arrays
    ref_q = atoms.calc.results["charges"]

    _in = {
        "coord": torch.as_tensor(atoms.get_positions()).unsqueeze(0),  # type: ignore
        "numbers": torch.as_tensor(atoms.get_atomic_numbers()).unsqueeze(0),  # type: ignore
        "charge": torch.tensor([0.0]),
    }
    _in = add_dftd3_keys(_in)
    _out = model(_in)

    e = _out["energy"].item()
    f = _out["forces"].squeeze(0).detach().cpu().numpy()
    q = _out["charges"].squeeze(0).detach().cpu().numpy()

    # Compare against stored reference values from caffeine.xyz
    np.testing.assert_allclose(e, ref_e, atol=1e-5)
    np.testing.assert_allclose(f, ref_f, atol=1e-4)
    np.testing.assert_allclose(q, ref_q, atol=1e-3)


class TestFromFile:
    """Tests for load_model() model loading."""

    @pytest.mark.slow
    def test_from_file_returns_module(self):
        """Test that loading model returns nn.Module."""
        p = get_model_path("aimnet2")
        model, _metadata = load_model(p, device="cpu")

        # Should return an nn.Module
        assert isinstance(model, nn.Module)

    @pytest.mark.slow
    def test_from_file_preserves_rxn_atomic_shift_precision(self, tmp_path):
        """load_model must preserve float64 rxn SAE values from the state dict."""
        from pathlib import Path

        model_def = Path(__file__).resolve().parents[1] / "aimnet" / "models" / "aimnet2_rxn.yaml"
        source_model = build_module(str(model_def))
        state_dict = source_model.state_dict()
        import yaml

        from aimnet.models.utils import strip_lr_modules_from_yaml

        model_config = yaml.safe_load(model_def.read_text())
        model_config = strip_lr_modules_from_yaml(model_config, state_dict)[0]
        model_yaml = yaml.dump(model_config, default_flow_style=False, sort_keys=False)

        # Reference self-atomic energies for H/C/N/O in eV.
        species = torch.tensor([1, 6, 7, 8])
        expected = torch.tensor(
            [
                -16.242692136220285,
                -1037.4940717993925,
                -1490.3881161953932,
                -2047.9442679022422,
            ],
            dtype=torch.float64,
        )
        shifts = state_dict["outputs.atomic_shift.shifts.weight"].detach().clone().double()
        shifts[species, 0] = expected
        state_dict["outputs.atomic_shift.shifts.weight"] = shifts

        model_path = tmp_path / "rxn_sae_precision.pt"
        torch.save(
            {
                "format_version": 2,
                "model_yaml": model_yaml,
                "state_dict": state_dict,
                "cutoff": 5.0,
                "needs_coulomb": True,
                "needs_dispersion": False,
                "coulomb_mode": "sr_embedded",
                "coulomb_sr_rc": 4.6,
                "coulomb_sr_envelope": "exp",
                "d3_params": None,
                "has_embedded_lr": True,
                "implemented_species": species.tolist(),
                "family": "rxn",
                "supports_charged_systems": False,
            },
            model_path,
        )

        model, metadata = load_model(str(model_path), device="cpu")

        actual = model.outputs.atomic_shift.shifts.weight.detach().cpu()
        assert actual.dtype == torch.float64
        torch.testing.assert_close(actual[species, 0], expected, rtol=0.0, atol=0.0)
        assert metadata["family"] == "rxn"

    @pytest.mark.slow
    def test_from_file_metadata(self):
        """Test that model returns correct metadata."""
        p = get_model_path("aimnet2")
        _, metadata = load_model(p, device="cpu")

        # Check metadata keys exist
        assert "format_version" in metadata
        assert "cutoff" in metadata
        assert "needs_coulomb" in metadata
        assert "needs_dispersion" in metadata
        assert "coulomb_mode" in metadata
        assert "d3_params" in metadata
        assert "implemented_species" in metadata

        # V2 models are format version 2
        assert metadata["format_version"] == 2

        # V2 models have external modules
        assert metadata["needs_coulomb"] is True
        assert metadata["needs_dispersion"] is True

        # V2 models have SR Coulomb embedded, need external LR
        assert metadata["coulomb_mode"] == "sr_embedded"

        # Cutoff should be extracted from model
        assert metadata["cutoff"] == 5.0

    def test_from_file_v2_extracts_d3_params(self):
        """Test that D3 parameters are extracted from a v2 artifact."""
        p = get_model_path("aimnet2")
        _, metadata = load_model(p, device="cpu")

        # Should have D3 params (model has embedded DFTD3)
        assert metadata["d3_params"] is not None
        d3 = metadata["d3_params"]
        assert "s6" in d3
        assert "s8" in d3
        assert "a1" in d3
        assert "a2" in d3

        # wB97M-D3 parameters
        assert d3["s6"] == 1.0
        assert abs(d3["s8"] - 0.3908) < 0.001
        assert abs(d3["a1"] - 0.566) < 0.001
        assert abs(d3["a2"] - 3.128) < 0.001

    @pytest.mark.slow
    def test_from_file_v2_extracts_species(self):
        """Test that implemented species are extracted from a v2 artifact."""
        p = get_model_path("aimnet2")
        _, metadata = load_model(p, device="cpu")

        species = metadata["implemented_species"]
        assert isinstance(species, list)
        assert len(species) > 0
        # AIMNet2 supports H, C, N, O, etc.
        assert 1 in species  # H
        assert 6 in species  # C
        assert 7 in species  # N
        assert 8 in species  # O

    @pytest.mark.slow
    def test_from_file_model_inference(self):
        """Test that load_model returns working model with correct metadata.

        Verifies that:
        - load_model() correctly loads the model and returns proper metadata
        - The model is callable and produces valid output
        - Metadata correctly indicates external modules are needed
        """
        p = get_model_path("aimnet2")
        model, metadata = load_model(p, device="cpu")

        # Verify model is callable and produces output
        _in = {
            "coord": torch.tensor([[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]]]),
            "numbers": torch.tensor([[8, 1]]),
            "charge": torch.tensor([0.0]),
        }
        _in = add_dftd3_keys(_in)

        with torch.no_grad():
            _out = model(_in)

        # Verify output contains expected keys
        assert "energy" in _out
        assert "charges" in _out
        assert torch.isfinite(_out["energy"]).all()

        # Verify metadata indicates correct external modules for v2 format
        assert metadata["needs_coulomb"] is True
        assert metadata["needs_dispersion"] is True
        assert metadata["coulomb_mode"] == "sr_embedded"

    def test_from_file_invalid_format_raises(self):
        """Test that invalid file format raises ValueError."""
        # Create a file with invalid format (just a tensor, not a model)
        with temp_file(suffix=".pt") as path:
            torch.save({"invalid": "data"}, str(path))
            with pytest.raises(ValueError, match="model_yaml"):
                load_model(str(path))


class TestNewFormat:
    """Tests for new format model loading and external module attachment."""

    @pytest.fixture
    def new_format_model(self, tmp_path):
        """Create a minimal new-format model file for testing."""
        import yaml

        # Build model from YAML config
        model = build_model(aimnet2_d3_def)

        # Get state dict and modify for new format (strip LR modules would happen in export)
        state_dict = model.state_dict()

        # Create minimal config without LRCoulomb/DFTD3 (simulating exported model)
        with open(aimnet2_d3_def, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        from aimnet.models.utils import strip_lr_modules_from_yaml

        config = strip_lr_modules_from_yaml(config, state_dict)[0]

        # Serialize config as YAML string
        model_yaml = yaml.dump(config, default_flow_style=False, sort_keys=False)

        # Create new format file with needs_coulomb=True, needs_dispersion=True
        new_format = {
            "format_version": 2,  # v2 = new .pt format
            "model_yaml": model_yaml,
            "cutoff": 5.0,
            "needs_coulomb": True,
            "needs_dispersion": True,
            "coulomb_mode": "sr_embedded",
            "coulomb_sr_rc": 4.6,
            "coulomb_sr_envelope": "exp",
            "has_embedded_lr": True,
            "d3_params": {"s6": 1.0, "s8": 0.3908, "a1": 0.566, "a2": 3.128},
            "implemented_species": [1, 6, 7, 8, 9, 16, 17],
            "state_dict": state_dict,
        }

        model_path = tmp_path / "test_model.pt"
        torch.save(new_format, model_path)
        return str(model_path)

    @pytest.mark.slow
    def test_from_file_new_format_loads(self, new_format_model):
        """Test that new format model loads correctly."""
        model, _metadata = load_model(new_format_model, device="cpu")

        # Should return an nn.Module (not ScriptModule)
        assert isinstance(model, nn.Module)
        assert not isinstance(model, torch.jit.ScriptModule)

    @pytest.mark.slow
    def test_from_file_new_format_metadata(self, new_format_model):
        """Test that new format model returns correct metadata."""
        _, metadata = load_model(new_format_model, device="cpu")

        # Check metadata keys
        assert metadata["format_version"] == 2  # New format is v2
        assert metadata["cutoff"] == 5.0
        assert metadata["needs_coulomb"] is True
        assert metadata["needs_dispersion"] is True
        assert metadata["coulomb_mode"] == "sr_embedded"
        assert metadata["coulomb_sr_rc"] == 4.6
        assert metadata["coulomb_sr_envelope"] == "exp"
        assert metadata["d3_params"] is not None
        assert metadata["implemented_species"] == [1, 6, 7, 8, 9, 16, 17]

    @pytest.mark.slow
    def test_from_file_new_format_d3_params(self, new_format_model):
        """Test that D3 parameters are correctly returned in metadata."""
        _, metadata = load_model(new_format_model, device="cpu")

        d3 = metadata["d3_params"]
        assert d3["s6"] == 1.0
        assert abs(d3["s8"] - 0.3908) < 0.001
        assert abs(d3["a1"] - 0.566) < 0.001
        assert abs(d3["a2"] - 3.128) < 0.001

    @pytest.mark.slow
    def test_calculator_attaches_external_coulomb(self, new_format_model):
        """Test that calculator attaches external LRCoulomb for new format models."""
        from aimnet.calculators import AIMNet2Calculator

        calc = AIMNet2Calculator(new_format_model)

        # Should have external Coulomb attached
        assert calc.external_coulomb is not None
        assert calc.external_coulomb.method == "simple"
        assert calc.external_coulomb.subtract_sr is False

    @pytest.mark.slow
    def test_calculator_attaches_external_dftd3(self, new_format_model):
        """Test that calculator attaches external DFTD3 for new format models."""
        from aimnet.calculators import AIMNet2Calculator

        calc = AIMNet2Calculator(new_format_model)

        # Should have external DFTD3 attached
        assert calc.external_dftd3 is not None
        assert abs(calc.external_dftd3.s8 - 0.3908) < 0.001

    @pytest.mark.slow
    def test_set_dftd3_cutoff_method(self, new_format_model):
        """Test set_dftd3_cutoff() method on calculator."""
        from aimnet.calculators import AIMNet2Calculator

        calc = AIMNet2Calculator(new_format_model)

        # Default cutoff should be 15.0
        assert calc.external_dftd3.smoothing_off == 15.0

        # Change cutoff with 10% smoothing width
        calc.set_dftd3_cutoff(20.0, 0.1)

        # Verify change
        assert calc.external_dftd3.smoothing_off == 20.0
        assert calc.external_dftd3.smoothing_on == 18.0  # 20.0 * (1 - 0.1)

    @pytest.fixture
    def new_format_no_coulomb(self, tmp_path):
        """Create new-format model without Coulomb (needs_coulomb=False)."""
        import yaml

        model = build_model(aimnet2_d3_def)
        state_dict = model.state_dict()

        with open(aimnet2_d3_def, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        from aimnet.models.utils import strip_lr_modules_from_yaml

        config = strip_lr_modules_from_yaml(config, state_dict)[0]
        model_yaml = yaml.dump(config, default_flow_style=False, sort_keys=False)

        # No external Coulomb/DFTD3
        new_format = {
            "format_version": 2,  # v2 = new .pt format
            "model_yaml": model_yaml,
            "cutoff": 5.0,
            "needs_coulomb": False,
            "needs_dispersion": False,
            "coulomb_mode": "none",
            "coulomb_sr_rc": None,
            "coulomb_sr_envelope": None,
            "d3_params": None,
            "implemented_species": [1, 6, 7, 8],
            "state_dict": state_dict,
        }

        model_path = tmp_path / "test_model_no_coulomb.pt"
        torch.save(new_format, model_path)
        return str(model_path)

    @pytest.mark.slow
    def test_calculator_no_external_modules_when_not_needed(self, new_format_no_coulomb):
        """Test that calculator doesn't attach external modules when not needed."""
        from aimnet.calculators import AIMNet2Calculator

        calc = AIMNet2Calculator(new_format_no_coulomb)

        # Should NOT have external modules
        assert calc.external_coulomb is None
        assert calc.external_dftd3 is None

    @pytest.mark.ase
    def test_new_format_inference(self):
        """Test that new format model can run inference via calculator.

        This test uses the standard v2 registry artifact to verify the
        loading and inference pipeline works.
        """
        pytest.importorskip("ase")
        from aimnet.calculators import AIMNet2Calculator

        # Use the standard aimnet2 model which is known to work
        calc = AIMNet2Calculator("aimnet2")

        # Simple water molecule input
        data = {
            "coord": torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "numbers": torch.tensor([8, 1, 1]),
            "charge": torch.tensor([0.0]),
        }

        # Should be able to run inference
        result = calc.eval(data)

        # Should have energy output
        assert "energy" in result
        assert result["energy"].shape == (1,)

    @pytest.mark.slow
    def test_export_load_roundtrip(self, tmp_path):
        """Test export -> load -> inference produces valid results.

        This test exercises the full pipeline:
        1. Build model from YAML, strip LR modules
        2. Build model from stripped config and load weights
        3. Save as v2 format and reload
        4. Run inference and verify energy is finite
        """
        import copy

        import yaml

        from aimnet.config import build_module
        from aimnet.models.utils import strip_lr_modules_from_yaml, validate_state_dict_keys

        # 1. Build original model and get state dict
        original_model = build_model(aimnet2_d3_def)
        original_sd = original_model.state_dict()

        # Load YAML config
        with open(aimnet2_d3_def, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # 2. Strip LR modules (simulating export)
        core_config, coulomb_mode, needs_dispersion, d3_params, coulomb_sr_rc, coulomb_sr_envelope, _disp_ptfile = (
            strip_lr_modules_from_yaml(config, original_sd)
        )
        core_yaml_str = yaml.dump(core_config, default_flow_style=False, sort_keys=False)

        # Build model from stripped config and load weights (like export does)
        core_model = build_module(copy.deepcopy(core_config))
        load_result = core_model.load_state_dict(original_sd, strict=False)

        # Validate keys
        real_missing, _real_unexpected = validate_state_dict_keys(load_result.missing_keys, load_result.unexpected_keys)
        # Expected: SRCoulomb missing, LRCoulomb/DFTD3 unexpected
        assert len(real_missing) == 0, f"Unexpected missing keys: {real_missing}"

        # Get state dict from the properly loaded model
        core_sd = core_model.state_dict()

        # Create v2 format file
        needs_coulomb = coulomb_mode == "sr_embedded"
        v2_format = {
            "format_version": 2,
            "model_yaml": core_yaml_str,
            "cutoff": 5.0,
            "needs_coulomb": needs_coulomb,
            "needs_dispersion": needs_dispersion,
            "coulomb_mode": coulomb_mode,
            "coulomb_sr_rc": coulomb_sr_rc if needs_coulomb else None,
            "coulomb_sr_envelope": coulomb_sr_envelope if needs_coulomb else None,
            "has_embedded_lr": needs_coulomb,
            "d3_params": d3_params if needs_dispersion else None,
            "implemented_species": [1, 6, 7, 8],
            "state_dict": core_sd,  # Use state dict from core model
        }

        model_path = tmp_path / "roundtrip_model.pt"
        torch.save(v2_format, model_path)

        # 3. Load with load_model
        loaded_model, metadata = load_model(str(model_path), device="cpu")

        # Verify metadata
        assert metadata["format_version"] == 2
        assert metadata["cutoff"] == 5.0
        assert metadata["needs_coulomb"] == needs_coulomb
        assert metadata["needs_dispersion"] == needs_dispersion

        # 4. Run inference
        _in = {
            "coord": torch.tensor([[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]]),
            "numbers": torch.tensor([[8, 1, 1]]),
            "charge": torch.tensor([0.0]),
        }
        _in = add_dftd3_keys(_in)

        with torch.no_grad():
            _out = loaded_model(_in)

        # Verify energy is finite
        assert "energy" in _out
        assert torch.isfinite(_out["energy"]).all(), "Energy should be finite"

    def test_strip_lr_modules_returns_disp_ptfile(self, tmp_path):
        """Test strip_lr_modules_from_yaml returns disp_ptfile path."""
        from aimnet.models.utils import strip_lr_modules_from_yaml

        # Create a dummy ptfile
        ptfile = tmp_path / "disp_params.pt"
        disp_params = torch.rand(64, 2)
        torch.save(disp_params, ptfile)

        # Create config with DispParam referencing ptfile
        config = {
            "class": "aimnet.models.AIMNet2",
            "kwargs": {
                "outputs": {
                    "c6_alpha": {
                        "class": "aimnet.modules.DispParam",
                        "kwargs": {"ptfile": str(ptfile)},
                    }
                }
            },
        }

        # Call strip_lr_modules_from_yaml with empty state dict
        result = strip_lr_modules_from_yaml(config, {})

        # Check disp_ptfile is returned (last element of tuple)
        assert result[-1] == str(ptfile)

        # Verify ptfile was stripped from config
        stripped_config = result[0]
        c6_alpha_kwargs = stripped_config["kwargs"]["outputs"]["c6_alpha"]["kwargs"]
        assert "ptfile" not in c6_alpha_kwargs

    def test_disp_param_shape_mismatch_handling(self, tmp_path):
        """Test that disp_param0 shape mismatch is handled correctly."""
        from aimnet.modules.lr import DispParam

        # Create DispParam with default (87, 2) placeholder
        module = DispParam()
        assert module.disp_param0.shape == (87, 2)

        # Create ptfile with different shape
        ptfile = tmp_path / "disp_params.pt"
        disp_params = torch.rand(64, 2)
        torch.save(disp_params, ptfile)

        # Load and inject (simulating what export_model does)
        loaded_params = torch.load(ptfile, map_location="cpu", weights_only=True)
        if module.disp_param0.shape != loaded_params.shape:
            module.disp_param0 = torch.zeros_like(loaded_params)
        module.disp_param0.copy_(loaded_params)

        # Verify shape is now (64, 2)
        assert module.disp_param0.shape == (64, 2)
        assert torch.allclose(module.disp_param0, disp_params)


def test_model_metadata_typeddict_includes_family_and_charge_fields():
    """ModelMetadata must declare family and supports_charged_systems as optional fields."""
    from typing import get_type_hints

    from aimnet.models.base import ModelMetadata

    hints = get_type_hints(ModelMetadata, include_extras=False)
    assert "family" in hints, "ModelMetadata missing 'family' field"
    assert "supports_charged_systems" in hints, "ModelMetadata missing 'supports_charged_systems' field"


@pytest.mark.slow
def test_load_model_propagates_family_and_charge_fields(tmp_path):
    """load_model must include family/supports_charged_systems in metadata when present in .pt."""
    import torch

    from aimnet.calculators.model_registry import get_model_path
    from aimnet.models.base import load_model

    # Take the existing aimnet2 .pt as a template; add the new fields; save; reload.
    src = get_model_path("aimnet2")
    raw = torch.load(src, map_location="cpu", weights_only=True)
    raw["family"] = "test-family"
    raw["supports_charged_systems"] = False

    out = tmp_path / "with_family.pt"
    torch.save(raw, str(out))

    _, metadata = load_model(str(out), device="cpu")
    assert metadata.get("family") == "test-family"
    assert metadata.get("supports_charged_systems") is False


@pytest.mark.slow
def test_load_v1_model_species_override_nan_pads_other_rows():
    """load_v1_model with implemented_species override must NaN-pad AFV rows
    for elements outside the supported set, write family/supports_charged_systems
    to metadata, AND keep atomic_shift in float64 (regression on .double() ordering)."""
    from pathlib import Path

    import pytest
    import torch

    src_jpt = Path("_tmp/model_1.jpt")
    src_yaml = Path("_tmp/config.yaml")
    if not src_jpt.exists() or not src_yaml.exists():
        pytest.skip("aimnet2-rxn JIT source not available in _tmp/; skipping override test")

    from aimnet.models.utils import load_v1_model

    species = [1, 6, 7, 8]
    model, metadata = load_v1_model(
        str(src_jpt),
        str(src_yaml),
        output_path=None,
        implemented_species=species,
        family="rxn",
        supports_charged_systems=False,
        verbose=False,
    )

    assert metadata["implemented_species"] == species
    assert metadata.get("family") == "rxn"
    assert metadata.get("supports_charged_systems") is False

    afv = model.afv.weight.data
    species_set = set(species)
    for z in range(1, afv.shape[0]):
        row = afv[z]
        if z in species_set:
            assert not torch.isnan(row).any(), f"row {z} (in species) must not be NaN"
        else:
            assert torch.isnan(row).all(), f"row {z} (out of species) must be all-NaN"

    # .double() ordering regression: atomic_shift dtype is float64.
    assert hasattr(model, "outputs") and hasattr(model.outputs, "atomic_shift")
    assert model.outputs.atomic_shift.shifts.weight.dtype == torch.float64


@pytest.mark.slow
def test_load_v1_model_without_overrides_is_backward_compatible():
    """Existing four families' conversions must still work when the new kwargs are omitted."""
    from pathlib import Path

    import pytest

    src_jpt = Path("_tmp/model_1.jpt")
    src_yaml = Path("_tmp/config.yaml")
    if not src_jpt.exists() or not src_yaml.exists():
        pytest.skip("JIT source not available")

    from aimnet.models.utils import load_v1_model

    _, metadata = load_v1_model(str(src_jpt), str(src_yaml), output_path=None, verbose=False)
    # No overrides → species derived from afv.weight (which for rxn means [1..63]).
    assert isinstance(metadata["implemented_species"], list)
    assert metadata.get("family") is None
    assert metadata.get("supports_charged_systems") is None


@pytest.mark.slow
def test_aimnet2_rxn_yaml_builds():
    """The architecture YAML for aimnet2-rxn must be loadable and produce a real AIMNet2 module."""
    import importlib.resources

    import yaml

    from aimnet.config import build_module

    yaml_text = importlib.resources.files("aimnet.models").joinpath("aimnet2_rxn.yaml").read_text()
    cfg = yaml.safe_load(yaml_text)
    model = build_module(cfg)

    # The reconstructed module must have the rxn output heads.
    assert hasattr(model, "outputs")
    assert hasattr(model.outputs, "energy_mlp")
    assert hasattr(model.outputs, "atomic_shift")
    assert hasattr(model.outputs, "atomic_sum")
    assert hasattr(model.outputs, "dipole")
    assert hasattr(model.outputs, "quadrupole")
    assert hasattr(model.outputs, "lrcoulomb")


def test_global_mode2_validates_before_int32_narrowing():
    """A float mode-2 matrix must be rejected before conversion to int32."""
    from aimnet.models.base import AIMNet2Base

    data = {
        "coord": torch.zeros((2, 4, 3), dtype=torch.float32),
        "numbers": torch.tensor([[6, 1, 1, 0], [8, 1, 1, 0]]),
        "charge": torch.zeros(2),
        "nbmat": torch.tensor([
            [[1.5, 2.0, 8.0], [0.0, 2.0, 8.0], [0.0, 1.0, 8.0], [8.0, 8.0, 8.0]],
            [[5.0, 6.0, 8.0], [4.0, 6.0, 8.0], [4.0, 5.0, 8.0], [8.0, 8.0, 8.0]],
        ]),
    }
    with pytest.raises(ValueError, match="integer dtype"):
        AIMNet2Base().prepare_input(data)


def test_global_mode2_full_model_cpu_batch_vs_individual():
    """Global mode-2 model energies are isolated per padded system."""
    model = build_model(aimnet2_d3_def).eval()
    B, N, M = 2, 4, 3
    coord = torch.tensor([
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 0.0]],
        [[2.0, 0.0, 0.0], [2.9, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 0.0]],
    ])
    numbers = torch.tensor([[8, 1, 1, 0], [6, 1, 1, 0]])
    nbmat = torch.full((B, N, M), B * N, dtype=torch.int64)
    for b in range(B):
        for i in range(N - 1):
            targets = [b * N + j for j in range(N - 1) if j != i]
            nbmat[b, i, : len(targets)] = torch.tensor(targets)
    data = {
        "coord": coord,
        "numbers": numbers,
        "charge": torch.zeros(B),
        "nbmat": nbmat,
        "nbmat_lr": nbmat,
        "nbmat_coulomb": nbmat,
        "nbmat_dftd3": nbmat,
    }
    with torch.no_grad():
        batched = model(data)["energy"]
        individual = []
        for b in range(B):
            single = {
                "coord": coord[b : b + 1],
                "numbers": numbers[b : b + 1],
                "charge": torch.zeros(1),
                "nbmat": torch.where(nbmat[b : b + 1] == B * N, torch.tensor(N), nbmat[b : b + 1] - b * N),
                "nbmat_lr": torch.where(nbmat[b : b + 1] == B * N, torch.tensor(N), nbmat[b : b + 1] - b * N),
                "nbmat_coulomb": torch.where(nbmat[b : b + 1] == B * N, torch.tensor(N), nbmat[b : b + 1] - b * N),
                "nbmat_dftd3": torch.where(nbmat[b : b + 1] == B * N, torch.tensor(N), nbmat[b : b + 1] - b * N),
            }
            individual.append(model(single)["energy"])
    torch.testing.assert_close(batched, torch.cat(individual), atol=1e-6, rtol=1e-5)


def test_global_mode2_model_revalidates_a_reused_dict():
    """A standalone model validates every call: the dict it returns carries no
    mark, so corrupting a neighbor matrix in place is caught on the next call."""
    from aimnet.models.base import AIMNet2Base

    data = {
        "coord": torch.zeros((2, 4, 3), dtype=torch.float32),
        "numbers": torch.tensor([[6, 1, 1, 0], [8, 1, 1, 0]]),
        "charge": torch.zeros(2),
        "nbmat": torch.tensor([
            [[1, 2, 8], [0, 2, 8], [0, 1, 8], [8, 8, 8]],
            [[5, 6, 8], [4, 6, 8], [4, 5, 8], [8, 8, 8]],
        ]),
    }
    out = AIMNet2Base().prepare_input(data)
    assert "_mode2_validated" not in out
    out["nbmat"][0, 0, 0] = 4  # system 0 pointing into system 1
    with pytest.raises(ValueError, match="batch interval"):
        AIMNet2Base().prepare_input(out)


def test_validate_state_dict_keys_ignores_legacy_species_buffer():
    from aimnet.models.utils import validate_state_dict_keys

    real_missing, real_unexpected = validate_state_dict_keys([], ["impemented_species"])
    assert real_missing == []
    assert real_unexpected == []


def test_load_v1_model_fails_on_mismatched_keys_and_remaps_modulelist(tmp_path):
    from unittest.mock import patch

    import yaml

    from aimnet.models.utils import load_v1_model
    from aimnet.modules import AtomicShift, AtomicSum

    class _LegacyHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(4, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(x)

    class _LegacyShift(nn.Module):
        def __init__(self):
            super().__init__()
            self.shifts = nn.Embedding(10, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _LegacyNoop(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _LegacyIndexedOutputs(nn.Module):
        def __init__(self):
            super().__init__()
            self.cutoff = 5.0
            self.afv = nn.Embedding(10, 4, padding_idx=0)
            self.register_buffer("impemented_species", torch.tensor([1, 6, 8]))
            self.outputs = nn.ModuleList([_LegacyHead(), _LegacyShift(), _LegacyNoop()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _NamedTarget(nn.Module):
        def __init__(self, outputs: dict):
            super().__init__()
            self.afv = nn.Embedding(10, 4, padding_idx=0)
            self.outputs = nn.ModuleDict(outputs)

    jpt_path = tmp_path / "legacy.jpt"
    legacy = _LegacyIndexedOutputs()
    with torch.no_grad():
        legacy.outputs[0].mlp[0].weight.fill_(0.25)
        legacy.outputs[1].shifts.weight.fill_(1.5)
    torch.jit.save(torch.jit.script(legacy), str(jpt_path))

    # 1. Matching ModuleList order remaps cleanly and loads exact weights.
    good_yaml = tmp_path / "good.yaml"
    good_cfg = {
        "class": "aimnet.models.AIMNet2",
        "kwargs": {
            "outputs": {
                "energy_mlp": {"class": "aimnet.modules.Output", "kwargs": {}},
                "atomic_shift": {
                    "class": "aimnet.modules.AtomicShift",
                    "kwargs": {"key_in": "energy", "key_out": "energy"},
                },
                "atomic_sum": {
                    "class": "aimnet.modules.AtomicSum",
                    "kwargs": {"key_in": "energy", "key_out": "energy"},
                },
            }
        },
    }
    good_yaml.write_text(yaml.safe_dump(good_cfg, sort_keys=False))
    out_good = tmp_path / "converted.pt"

    def _build_target(cfg):
        outs = {}
        for name in cfg["kwargs"]["outputs"]:
            if name in ("energy_mlp", "extra_head"):
                outs[name] = _LegacyHead()
            elif name == "atomic_shift":
                outs[name] = AtomicShift("energy", "energy", num_types=10)
            elif name == "atomic_sum":
                outs[name] = AtomicSum("energy", "energy")
        return _NamedTarget(outs)

    with patch("aimnet.config.build_module", side_effect=_build_target):
        model, _ = load_v1_model(str(jpt_path), str(good_yaml), str(out_good), verbose=False)
    assert out_good.exists()
    torch.testing.assert_close(model.outputs["energy_mlp"].mlp[0].weight, legacy.outputs[0].mlp[0].weight)
    torch.testing.assert_close(
        model.outputs["atomic_shift"].shifts.weight, legacy.outputs[1].shifts.weight.double()
    )

    # 2. Mismatched YAML (missing keys) raises RuntimeError and never writes output.
    bad_yaml = tmp_path / "bad.yaml"
    bad_cfg = {
        "class": "aimnet.models.AIMNet2",
        "kwargs": {
            "outputs": {
                "energy_mlp": good_cfg["kwargs"]["outputs"]["energy_mlp"],
                "atomic_shift": good_cfg["kwargs"]["outputs"]["atomic_shift"],
                "atomic_sum": good_cfg["kwargs"]["outputs"]["atomic_sum"],
                "extra_head": good_cfg["kwargs"]["outputs"]["energy_mlp"],
            }
        },
    }
    bad_yaml.write_text(yaml.safe_dump(bad_cfg, sort_keys=False))
    out_bad = tmp_path / "should_not_exist.pt"
    with patch("aimnet.config.build_module", side_effect=_build_target), pytest.raises(RuntimeError, match="Missing"):
        load_v1_model(str(jpt_path), str(bad_yaml), str(out_bad), verbose=False)
    assert not out_bad.exists()

    # 3. Out-of-range legacy index raises RuntimeError and never writes output.
    short_yaml = tmp_path / "short.yaml"
    short_cfg = {
        "class": "aimnet.models.AIMNet2",
        "kwargs": {"outputs": {"energy_mlp": good_cfg["kwargs"]["outputs"]["energy_mlp"]}},
    }
    short_yaml.write_text(yaml.safe_dump(short_cfg, sort_keys=False))
    out_short = tmp_path / "should_not_exist_2.pt"
    with (
        patch("aimnet.config.build_module", side_effect=_build_target),
        pytest.raises(RuntimeError, match="index 1"),
    ):
        load_v1_model(str(jpt_path), str(short_yaml), str(out_short), verbose=False)
    assert not out_short.exists()


def test_strip_lr_modules_detects_indexed_modulelist_coulomb():
    from aimnet.models.utils import strip_lr_modules_from_yaml

    class _DummyLRC(nn.Module):
        def __init__(self):
            super().__init__()
            self.rc = 4.6

    class _IndexedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.outputs = nn.ModuleList([nn.Identity(), _DummyLRC()])

    cfg = {
        "class": "aimnet.models.AIMNet2",
        "kwargs": {
            "outputs": {
                "energy_mlp": {"class": "aimnet.modules.MLP"},
                "lrcoulomb": {"class": "aimnet.modules.LRCoulomb", "kwargs": {"rc": 4.6}},
            }
        },
    }
    core_cfg, coulomb_mode, needs_disp, d3_params, rc, env, _ = strip_lr_modules_from_yaml(cfg, _IndexedModel())
    assert coulomb_mode == "sr_embedded"
    assert rc == 4.6
    assert needs_disp is False
    assert "srcoulomb" in core_cfg["kwargs"]["outputs"]
    assert "lrcoulomb" not in core_cfg["kwargs"]["outputs"]
