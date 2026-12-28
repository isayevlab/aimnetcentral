# Model Format and Conversion

This document describes the AIMNet2 model format, metadata structure, and conversion between legacy and new formats. It reflects the current implementation in `aimnet.models.base`, `aimnet.models.utils`, and `aimnet.calculators.calculator`.

## Model Formats

AIMNet2 supports two model formats:

| Format | Extension | Version | Description |
| --- | --- | --- | --- |
| Legacy | `.jpt` | 1 | TorchScript JIT-compiled model with embedded LR modules |
| New | `.pt` | 2 | State dict with embedded YAML config and metadata |

### Format Detection

When loading a model via `load_model()`, the suffix determines the loader:

- **`.jpt` (case-insensitive)**: `torch.jit.load()` through `load_legacy_jit()`
- **Every other suffix, including `.pt`**: exactly one restricted `torch.load(..., weights_only=True)` call, followed by v2 envelope and YAML validation

A TorchScript archive named `.pt` is not a legacy model for dispatch purposes: rename it to `.jpt` or convert it to v2. A v2 dictionary named `.jpt` is sent to `torch.jit.load()` and is not retried with pickle loading.

`.jpt` loading is a trusted-code boundary. TorchScript is not a sandbox, so load only files whose source and embedded code you trust.

## Metadata Structure

Model metadata is returned by `load_model()` as a `ModelMetadata` TypedDict. For early v2 bundles that predate `format_version`, `load_model()` defaults to `format_version=2`.

### Core Fields

| Field | Type | Description |
| --- | --- | --- |
| `format_version` | `int` | `1` = legacy JIT, `2` = new format (default for early v2 bundles) |
| `cutoff` | `float` | Model short-range cutoff radius (Å) |
| `implemented_species` | `list[int]` | Supported atomic numbers |
| `family` | `str \| None` | Released model family used for calculator defaults |
| `supports_charged_systems` | `bool \| None` | Whether the model supports charged systems |
| `has_embedded_lr` | `bool` | Whether long-range behavior is embedded |
| `has_embedded_d3ts` | `bool` | Whether D3TS dispersion is embedded |

### Coulomb Configuration

| Field | Type | Description |
| --- | --- | --- | --- |
| `needs_coulomb` | `bool` | If `True`, calculator should add external Coulomb |
| `coulomb_mode` | `str` | What's embedded: `"sr_embedded"`, `"full_embedded"`, or `"none"` |
| `coulomb_sr_rc` | `float | None` | SR Coulomb cutoff (only if `coulomb_mode="sr_embedded"`) |
| `coulomb_sr_envelope` | `str | None` | Envelope function: `"exp"` (mollifier) or `"cosine"` |

### Dispersion Configuration

| Field | Type | Description |
| --- | --- | --- | --- |
| `needs_dispersion` | `bool` | If `True`, calculator should add external DFTD3 |
| `d3_params` | `dict | None` | D3 parameters: `{s6, s8, a1, a2}` |

### Validation Semantics

Validation is deliberately layered:

1. **Envelope/schema validation** checks the v2 dictionary, safe YAML, forbidden keys, authorized imports, scalar ranges, and tensor-only state values. An omitted v2 `format_version` defaults to 2; an explicit value must be the integer `2`.
2. **Structural validation** checks intrinsic facts that caller flags cannot change. For example, `sr_embedded` requires a valid SR cutoff/envelope and embedded LR metadata, while embedded D3TS also requires embedded LR.
3. **Canonical validation** adds distribution invariants for official registry artifacts, registry-backed HF fallback, and newly exported artifacts. It requires action flags and complete external-D3 metadata to agree with the artifact contents.
4. **Effective validation** runs in the calculator after family defaults and explicit `needs_coulomb`/`needs_dispersion` flags are resolved. It permits explicit disabling of external components after structural validation, but rejects incompatible enabled components.

Direct local v2 artifacts and complete third-party HF repositories require structural consistency rather than canonical action flags, preserving explicit calculator override compatibility.

## Which Format Should I Use?

### Decision Matrix

| Scenario | Format | Model Type | Notes |
| --- | --- | --- | --- |
| Training new model | v2 (.pt) | Export after training | Flexible, modern |
| Need runtime Coulomb control | v2 (.pt) | Convert from v1 if needed | Switch simple/DSF/Ewald/PME |
| Production inference | v2 (.pt) | Preferred | Smaller, more flexible |
| Legacy deployment | v1 (.jpt) | Keep as-is | If compatibility required |
| Experimenting with methods | v2 (.pt) | Required | Runtime reconfiguration |
| Fixed pipeline | Either | Use what works | No strong preference |

### Quick Selection Guide

**Use v2 (.pt) if:**

- Training new models
- Need to try different Coulomb methods
- Want runtime flexibility
- Prefer modern PyTorch features

**Keep v1 (.jpt) if:**

- Existing deployment works
- Don't need to change methods
- Legacy compatibility required
- No issues with current setup

## Coulomb Modes

The `coulomb_mode` field describes what Coulomb treatment is embedded in the model.

### Coulomb Mode Comparison

```
┌─────────────────────────────────────────────────────────────────┐
│ sr_embedded (v2 format - RECOMMENDED)                           │
├─────────────────────────────────────────────────────────────────┤
│ Model:      E_NN - E_SR (SR Coulomb subtracted)                 │
│ Calculator: + E_full (adds full Coulomb externally)             │
│ Total:      E_NN + E_LR (SR cancels out)                        │
│                                                                 │
│ Runtime control: ✓ Can switch simple/DSF/Ewald/PME              │
│ File size:       Smaller (no LR modules embedded)               │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ full_embedded (v1 legacy format)                                │
├─────────────────────────────────────────────────────────────────┤
│ Model:      E_NN + E_Coulomb (full Coulomb embedded in JIT)     │
│ Calculator: (nothing)                                           │
│ Total:      E_NN + E_Coulomb                                    │
│                                                                 │
│ Runtime control: ✗ Fixed method, warning only                   │
│ File size:       Larger (modules in JIT)                        │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ none (no Coulomb)                                               │
├─────────────────────────────────────────────────────────────────┤
│ Model:      E_NN only                                           │
│ Calculator: (nothing)                                           │
│ Total:      E_NN                                                │
│                                                                  │
│ Runtime control: N/A                                            │
│ Use case:       Models without electrostatics                   │
└─────────────────────────────────────────────────────────────────┘
```

### `"sr_embedded"`

- Model has **SRCoulomb** (short-range) embedded
- Model outputs: `E_NN - E_SR`
- Calculator adds **full** Coulomb externally: `E_total = (E_NN - E_SR) + E_full = E_NN + E_LR`
- Uses `coulomb_sr_rc` and `coulomb_sr_envelope` from metadata
- User can switch Coulomb method (simple/DSF/Ewald/PME) at runtime via `set_lrcoulomb_method()`

#### SR Coulomb Cutoff (`coulomb_sr_rc`)

The short-range Coulomb cutoff defines the distance within which SR Coulomb interactions are computed by the embedded `SRCoulomb` module.

**Constraint:** `coulomb_sr_rc <= model cutoff`

The SR cutoff must be less than or equal to the model's short-range cutoff (`cutoff`) because:

- SRCoulomb uses the same neighbor list as the neural network
- Atom pairs beyond the model cutoff are not visible to SRCoulomb
- Typical value: 4.6 Å (with model cutoff of 5.0 Å)

#### SR Envelope (`coulomb_sr_envelope`)

The envelope function defines how the SR interaction decays at the cutoff:

- `"exp"`: Smooth mollifier-based decay (default)
- `"cosine"`: Cosine-based decay

### `"full_embedded"`

- Legacy JIT model with **full Coulomb** embedded
- Model outputs: `E_NN + E_Coulomb` directly
- No external Coulomb needed (`needs_coulomb=False`)
- Coulomb method cannot be changed at runtime

### `"none"`

- No Coulomb treatment in model
- `needs_coulomb=False`
- Model outputs: `E_NN` only

## Dispersion Modes

### External DFTD3 (`needs_dispersion=True`)

- DFTD3/D3BJ module removed from model during export, whatever its output is called
- D3 parameters (`s6`, `s8`, `a1`, `a2`) stored in `d3_params` metadata
- Calculator creates external DFTD3 module
- Cutoff can be configured via `set_dftd3_cutoff()` for external DFTD3 only

**Note:** DFTD3 cutoff/smoothing values are not currently stored in metadata. External DFTD3 defaults to 15.0 Å cutoff and 0.8 smoothing fraction unless overridden at runtime.

### Embedded D3TS

- D3TS (learned parameters) remains embedded in model, whatever its output is called
- `needs_dispersion=False` and `has_embedded_d3ts=True` for D3TS models
- Cannot be modified at runtime

Versions 0.2.5 and 0.2.6 refuse to load a file with `has_embedded_d3ts=True` if the output has any other name than `d3ts`. Use the name `d3ts` for a model that has to load there.

Export and conversion refuse a model that has both kinds of dispersion, which would count it twice, or more than one DFTD3/D3BJ output.

### No Dispersion

- `needs_dispersion=False` and no D3TS
- Model outputs energy without dispersion correction

## File Structure

### New Format (.pt)

```python
{
    "format_version": 2,        # Default for early v2 bundles may be omitted
    "model_yaml": str,           # Core model YAML config (no LR modules)
    "cutoff": float,
    "needs_coulomb": bool,
    "needs_dispersion": bool,
    "coulomb_mode": str,
    "coulomb_sr_rc": float | None,
    "coulomb_sr_envelope": str | None,
    "d3_params": dict | None,    # DFTD3 params for external use
    "implemented_species": list[int],
    "has_embedded_lr": bool,
    "has_embedded_d3ts": bool,
    "family": str | None,
    "supports_charged_systems": bool | None,
    "state_dict": dict,          # Model weights (SAE baked in)
}
```

### Legacy Format (.jpt)

TorchScript module with attributes:

- `cutoff`: Model cutoff
- `cutoff_lr`: Long-range cutoff (if applicable)
- LRCoulomb and DFTD3/D3BJ modules embedded

The loader synthesizes version-1 metadata with `has_embedded_lr=True`, `coulomb_mode="full_embedded"`, and both external-module action flags disabled.

## Exporting Models

Use the `aimnet export` CLI command:

```bash
aimnet export weights.pt model_v2.pt --model config.yaml --sae sae.yaml
```

### Export Process

1. Load model YAML config, SAE (self-atomic energies), and weights
2. Strip LRCoulomb/DFTD3 modules from config
3. Add SRCoulomb if LRCoulomb was present (requires determinable `rc`)
4. Build core model from modified config
5. Load weights and check that none are missing or left over (see [Weights That Do Not Match](#weights-that-do-not-match))
6. Bake SAE into `atomic_shift.shifts.weight` as float64
7. Mask unimplemented species (set NaN in `afv.weight`)
8. Save with metadata

### Export Options

```bash
aimnet export weights.pt model.pt \
    --model config.yaml \
    --sae sae.yaml \
    --needs-coulomb \
    --needs-dispersion
```

Explicit flags override auto-detection from config, subject to canonical consistency: `--no-coulomb` is invalid when `sr_embedded` is detected, and enabled dispersion requires `s8`, `a1`, and `a2`. For a trusted local custom constructor, repeat `--model-import-path` with each exact dotted path or trusted namespace pattern required by the model YAML.

Export validates the complete canonical artifact before serialization. It writes a sibling temporary file and atomically replaces the destination only after serialization succeeds, so validation or save failures preserve an existing output file.

### Weights That Do Not Match

If the weights file lacks a tensor that the model needs, or has one with no place in the model built from the YAML, the command lists the keys, exits with a nonzero status, and writes no file. Only these differences are accepted:

- Weights of the `LRCoulomb` and `DFTD3`/`D3BJ` outputs, which export replaces by metadata, and the cutoff of the `SRCoulomb` that it adds.
- The mass table (`outputs.dipole.mass`, `outputs.quadrupole.mass`) of a `dipole` or `quadrupole` output that only the weights file or only the YAML has.
- The reference data of a `DispParam` with a `ptfile`, which is read from that file.

If the weights contain a tabulated DFT-D3 output that the YAML does not list, export stops as well, because the model would lose its dispersion energy. Add the output to the YAML, or pass `--no-dispersion` to export the model without it.

Models exported with version 0.2.6 or earlier may contain untrained weights if the command printed `WARNING: Unexpected missing keys`. Export those again.

## Converting Legacy Models

Use the `aimnet convert` CLI command:

```bash
aimnet convert model.jpt config.yaml model_v2.pt
```

### Conversion Process

1. Load legacy JIT model and YAML config
2. Extract `cutoff` from model attribute
3. Extract `implemented_species` from `afv.weight` (non-NaN entries)
4. If the archive stores its outputs without names, match them to the YAML outputs (see [Unnamed Outputs](#unnamed-outputs))
5. Strip LR modules from config, add SRCoulomb if needed (requires determinable `rc`)
6. Build core model from modified config
7. Convert `atomic_shift` to float64 before loading weights
8. Load weights from JIT state dict
9. Validate keys: apart from the expected changes below, any missing or leftover weight is an error and no file is written; a species list in the archive that disagrees with step 3 gives a warning
10. Save with metadata

### Key Changes During Conversion

| Legacy                | New                         |
| --------------------- | --------------------------- |
| `outputs.lrcoulomb.*` | Removed                     |
| `DFTD3`/`D3BJ` output | Removed                     |
| (none)                | `outputs.srcoulomb.*` added |
| `outputs.<index>.*`   | `outputs.<YAML name>.*`     |
| `impemented_species`  | Removed (sic)               |

A YAML may also add a `dipole` (`Dipole`) or `quadrupole` (`Quadrupole`) output to an archive with named outputs. Their only state is a table of atomic masses that the constructor fills in.

### Unnamed Outputs

Some legacy archives, such as AQuaRef, store their outputs as a list, so the weights are called `outputs.0.*`, `outputs.1.*`, and so on. The converter matches each one to the YAML output at the same position and gives it that output's name. Conversion stops with an error if any of these checks fails:

- The YAML lists as many outputs as the archive, in the same order.
- The class is the same at every position. `D3BJ`, the former name of `DFTD3`, counts as `DFTD3`.
- `key_in` and `key_out`, where the YAML states them, are the same.
- For outputs that stay in the model, the submodules, their classes and their settings are the same, for example the activation of an `Output` or the `cutoff_fn` of an `SRRep`.
- The archive tells its outputs apart. Two outputs with the same class and weight shapes are refused if the archive does not expose a `key_in` or `key_out` that the YAML states for them and they could be exchanged unnoticed.
- The archive does not have both tabulated (`DFTD3`) and learned (`D3TS`) dispersion, or more than one tabulated dispersion output.
- The reserved names below are used for their classes, and only for them.

| Reserved name   | Class             |
| --------------- | ----------------- |
| `lrcoulomb`     | `LRCoulomb`       |
| `srcoulomb`     | `SRCoulomb`       |
| `dftd3`, `d3bj` | `DFTD3` or `D3TS` |
| `d3ts`          | `D3TS`            |

Only what the archive exposes can be checked. If it does not expose a setting, the converter gives a warning that names the setting, and the value is used without a check. If the warning names a D3 parameter (`s6`, `s8`, `a1` or `a2`), check `d3_params` in the metadata, because a default may have been recorded. Settings that only the archive has are not reported, and the `envelope` of `LRCoulomb` is not checked: the converter always uses `exp`. Values stored as weights or buffers, such as the `rc` of `SRRep`, come from the archive, and so do the Coulomb cutoff and the D3 parameters in the metadata.

For archives with named outputs, only the names and shapes of the weights are checked, and that a dispersion output is tabulated or learned in both the archive and the YAML. Other differences in classes and settings are not detected, so compare energies as described in [Validate Conversion](#3-validate-conversion).

## Loading Models

```python
from aimnet.models.base import load_model

model, metadata = load_model("model.pt", device="cuda")

# Access metadata
print(metadata["cutoff"])
print(metadata["needs_coulomb"])
print(metadata["coulomb_mode"])
```

For a trusted legacy model, use the explicit loader:

```python
from aimnet.models import load_legacy_jit

model, metadata = load_legacy_jit("legacy.jpt", device="cpu")
```

### Loading Behavior

- New format: Restricted-loads the envelope, validates the schema and model YAML, then builds the model and loads its state dict
- Legacy format: Only a `.jpt` suffix routes to `torch.jit.load()`
- Metadata always returned as `ModelMetadata` dict
- v2 and safetensors weights are loaded on CPU; `atomic_shift` is converted to float64 before state loading, then the completed model moves to the requested device once
- Missing real state-dict keys are fatal. Unexpected real keys warn for direct custom/HF artifacts and fail for registry artifacts; known format-migration keys remain filtered.
- Direct, registry, and HF v2 paths share the same construction and state-loading behavior while retaining source-specific import and unexpected-key policies. These assembly and registry-policy helpers are implementation contracts, not additional stable top-level `aimnet.models` APIs.

Official models are not currently bundled in wheels or source distributions. Registry artifacts are downloaded on demand and every cached, downstream- bundled, or downloaded candidate must match the registry SHA-256 digest before use. A stale bundled candidate fails closed rather than being replaced by a download.

### Model YAML import policy

Model YAML keys like `class` and `activation_fn` contain dotted references to Python classes or functions. AIMNet validates these references against the public `aimnet.models.ALLOWED_MODEL_IMPORT_PATHS` set:

```python
ALLOWED_MODEL_IMPORT_PATHS = frozenset({
    "aimnet.models.AIMNet2",
    "aimnet.models.aimnet2.AIMNet2",
    "aimnet.modules.AtomicShift",
    "aimnet.modules.AtomicSum",
    "aimnet.modules.Dipole",
    "aimnet.modules.Output",
    "aimnet.modules.Quadrupole",
    "aimnet.modules.SRCoulomb",
    "aimnet.modules.SRRep",
    "aimnet.modules.core.SRRep",
    "aimnet.modules.D3TS",
    "aimnet.modules.lr.D3TS",
    "aimnet.modules.lr.DispParam",
    "torch.nn.GELU",
    "torch.nn.init.xavier_normal_",
})
```

Default imports are role-specific: AIMNet paths are model classes, `torch.nn.GELU` is the activation, and `torch.nn.init.xavier_normal_` is the initializer. Other `torch.nn` symbols such as `Linear`, `ReLU`, or `uniform_` must be supplied explicitly for a direct custom artifact. Training-only keys such as `fn`, `trainer`, and `evaluator` are rejected in inference artifacts.

This release intentionally changes compatibility. To migrate:

- Rename a trusted TorchScript `model.pt` to `model.jpt`, or convert it to v2 with `aimnet convert`.
- Write `./name`, `../name`, or an absolute path when a local file collides with a registry name.
- Fix inconsistent metadata and regenerate incomplete artifacts; disabling import checks does not disable metadata or state-dict validation.
- Add each trusted custom import explicitly through `model_import_paths`; do not restore the broad namespace.
- Treat registry checksum failures as provenance failures; do not replace the committed digest.

Direct local v2 files and complete Hugging Face repositories support three import modes:

- `extend` (default): trust `ALLOWED_MODEL_IMPORT_PATHS` plus `model_import_paths`.
- `replace`: trust only `model_import_paths`, which must be nonempty.
- `unsafe`: skip import-path checks. `model_import_paths` must be `None`. This can execute arbitrary imported code during model construction, so use it only for locally trusted artifacts.

Caller-supplied entries may be exact dotted paths or namespace patterns ending in `.*`; each supplied entry is available to the class, activation, and initializer roles. For example:

```python
from aimnet.models import load_model

model, metadata = load_model(
    "custom.pt",
    model_import_paths={"my_package.models.*"},
    model_import_mode="extend",
)
```

`unsafe` does not relax restricted deserialization, YAML parsing, metadata validation, or state-dict validation. Official registry names, registry metadata fallbacks, raw `nn.Module` inputs, and `.jpt` files accept only the default import settings.

## Metadata Behavior Summary

| Model Type | `needs_coulomb` | `coulomb_mode` | Calculator Behavior |
| --- | --- | --- | --- |
| New with Coulomb | `True` | `"sr_embedded"` | Adds external LRCoulomb |
| New without Coulomb | `False` | `"none"` | No external Coulomb |
| Legacy JIT | `False` | `"full_embedded"` | Coulomb embedded in JIT |

| Model Type | `needs_dispersion` | Calculator Behavior |
| --- | --- | --- |
| New with DFTD3/D3BJ | `True` | Adds external DFTD3 |
| New with D3TS | `False` | D3TS embedded |
| New without dispersion | `False` | No dispersion |
| Legacy with DFTD3 | `False` | Embedded in JIT (d3_params extracted for diagnostics) |

## API Reference

### `load_model(path, device="cpu", *, model_import_paths=None, model_import_mode="extend")`

Load model from file with suffix-based format dispatch.

**Parameters:**

- `path` (`str`): Path to model file (`.pt` or `.jpt`)
- `device` (`str`): Device to load model on
- `model_import_paths` (`Collection[str] | None`): Python import paths trusted for a direct v2 artifact. Entries may be exact dotted paths or namespaces ending in `.*`; each entry applies to every supported model-YAML import field.
- `model_import_mode` (`"extend" | "replace" | "unsafe"`): `extend` adds caller paths to the defaults, `replace` uses only caller paths, and `unsafe` skips import-path checks. See [Model YAML import policy](#model-yaml-import-policy).

Registry protection depends on preserving source information:

- `resolve_model("aimnet2")` and `AIMNet2Calculator("aimnet2")` recognize registry names and aliases.
- Hugging Face configurations without `model_yaml` retain registry provenance when they fall back to registry metadata.
- `load_model(get_model_path("aimnet2"))` receives only a file path and therefore treats the file as a direct artifact.

**Returns:**

- `model` (`nn.Module`): Loaded model
- `metadata` (`ModelMetadata`): Metadata dictionary

### `ModelMetadata` (TypedDict)

See [Metadata Structure](#metadata-structure) for field definitions.

### Migration Guide

### Why Migrate to v2 Format?

**Benefits of v2 (.pt) over v1 (.jpt):**

- **Runtime flexibility**: Change Coulomb method (simple/DSF/Ewald/PME) without retraining
- **Smaller files**: Separate external modules reduce file size
- **Better debugging**: Access model structure and weights directly
- **Modern workflow**: Compatible with latest PyTorch features
- **Metadata**: Rich metadata for validation and documentation

**When to convert:**

- You have legacy `.jpt` models and want runtime Coulomb control
- You're training new models (use v2 from the start)
- You need to modify model architecture post-training

**When to keep v1:**

- Legacy compatibility required
- Model works fine and no new features needed
- Deployment pipeline expects JIT models

### Step-by-Step Migration

#### 1. Prepare Required Files

You'll need:

- `model.jpt` - Your legacy JIT model
- `config.yaml` - Original model configuration

```bash
# If you don't have config.yaml, you may need to reconstruct it
# from training logs or model inspection
```

#### 2. Run Conversion

```bash
aimnet convert model.jpt config.yaml model_v2.pt
```

**What happens during conversion:**

- Extracts model weights from JIT state dict
- Strips embedded LRCoulomb/DFTD3 modules
- Adds SRCoulomb if LRCoulomb was present
- Preserves atomic shifts (SAE) as float64
- Detects implemented species from weights
- Generates metadata dictionary

#### 3. Validate Conversion

```python
from aimnet.calculators import AIMNet2Calculator
import torch

# Load both models
calc_v1 = AIMNet2Calculator("model.jpt")
calc_v2 = AIMNet2Calculator("model_v2.pt")

# Test data
data = {
    "coord": torch.randn(10, 3),
    "numbers": torch.randint(1, 9, (10,)),
    "charge": 0.0,
}

# Compare energies (should match within tolerance)
result_v1 = calc_v1(data, forces=True)
result_v2 = calc_v2(data, forces=True)

energy_diff = (result_v1["energy"] - result_v2["energy"]).abs()
force_diff = (result_v1["forces"] - result_v2["forces"]).abs().max()

print(f"Energy difference: {energy_diff:.2e} eV")
print(f"Max force difference: {force_diff:.2e} eV/Å")

assert energy_diff < 1e-5, "Energy mismatch!"
assert force_diff < 1e-4, "Force mismatch!"
```

**Expected differences:**

- Energies: < 1e-5 eV (numerical precision)
- Forces: < 1e-4 eV/Å (gradient precision)

#### 4. Test Runtime Flexibility

```python
# v2 models support runtime method changes
calc_v2.set_lrcoulomb_method("dsf", cutoff=15.0)
result_dsf = calc_v2(data)

calc_v2.set_lrcoulomb_method("ewald", ewald_accuracy=1e-6)
result_ewald = calc_v2(data)

calc_v2.set_lrcoulomb_method("pme", ewald_accuracy=1e-6)
result_pme = calc_v2(data)

# v1 models show warning but don't change
calc_v1.set_lrcoulomb_method("dsf", cutoff=15.0)
# Warning: Cannot change method for legacy models
```

### Common Conversion Issues

#### Issue: Missing config.yaml

**Problem:** You have a `.jpt` model but no configuration file.

**Solution:** Inspect the model to reconstruct config:

```python
import torch
model = torch.jit.load("model.jpt")

# Inspect attributes
print(f"Cutoff: {model.cutoff}")
print(f"Cutoff LR: {model.cutoff_lr}")

# May need to manually create config based on model structure
```

#### Issue: Weight Mismatch

**Problem:** Conversion stops with one of these errors, and no file is written:

| Error | Meaning |
| --- | --- |
| `The weights in ... do not match the model built from the YAML config` | Weights are missing from the archive or have no place in the model |
| `size mismatch for ...` | An architecture setting such as `hidden`, `nfeature` or `aim_size` differs |
| `The archive has ... unnamed outputs [...], but the YAML has ...` | The number of outputs differs |
| `The YAML outputs do not match the archive` | A class, `key_in`, `key_out` or reserved name differs, or two outputs cannot be told apart |
| `The YAML output settings do not match the archive` | A submodule or setting inside an output differs |

**Solution:** The YAML does not describe this archive. The error lists what differs. Compare it with what the archive contains:

```python
import torch

model = torch.jit.load("model.jpt", map_location="cpu")
for name, module in model.outputs.named_children():
    print(name, module.original_name, getattr(module, "key_out", None))
print(list(model.state_dict()))
```

- For named outputs, use the archive's names in the YAML `outputs` section.
- For outputs numbered `0`, `1`, ..., list the same classes in the same order under names of your choice, subject to the rules in [Unnamed Outputs](#unnamed-outputs).

Files converted with version 0.2.6 or earlier may contain untrained weights if the converter printed `WARNING: Unexpected missing keys`. Convert those archives again.

In some legacy archives the learned dispersion module has the class name `D3BJ`. The YAML must list it as `D3TS`. The converter now stops if the YAML omits this output or lists it as `DFTD3` or `D3BJ`, but version 0.2.6 and earlier replaced it by an external DFT-D3 with the wrong parameters. Convert a model again if it was made that way. The converted file no longer contains the module, so loading it gives no error.

#### Issue: Implemented Species Mismatch

**Problem:** Converted model has wrong `implemented_species`.

**Solution:** Species are auto-detected from non-NaN entries in `afv.weight`. Verify:

```python
from aimnet.models.base import load_model
model, metadata = load_model("model_v2.pt")
print(metadata["implemented_species"])

# If wrong, may need to fix config before conversion
```

### Exporting New Models

For newly trained models, export directly to v2:

```bash
aimnet export weights.pt model_v2.pt \
    --model config.yaml \
    --sae sae.yaml
```

**Optional flags:**

```bash
# Override auto-detection
--needs-coulomb       # Force external Coulomb
--needs-dispersion    # Force external DFTD3
--no-coulomb          # Disable external Coulomb when structurally compatible
--no-dispersion       # Disable external DFTD3
--model-import-path my_package.models.*  # Trust custom local export constructors
```

## CLI Commands

```bash
# Export trained model
aimnet export weights.pt output.pt --model config.yaml --sae sae.yaml

# Convert legacy JIT model
aimnet convert model.jpt config.yaml output.pt

# Calculate SAE from dataset
aimnet calc_sae dataset.h5 sae.yaml
```

## Weight hosting and immutability policy

Published model artifacts are hosted under `https://storage.googleapis.com/aimnetcentral/aimnet2v2/`. Objects under this prefix are immutable: once a file is referenced by a released model registry, its bytes are never overwritten or deleted. Updated weights always get a new object path and a new registry entry. Released packages pin each artifact's SHA-256, so any hosting change that altered bytes would hard-fail rather than load silently different physics.
