# AIMNet2Calculator

This document provides detailed documentation of the `AIMNet2Calculator` class behavior.

## Overview

`AIMNet2Calculator` is a helper class for loading AIMNet2 models and performing inference. It handles:

- Model loading (from registry, file path, or `nn.Module`)
- External long-range (LR) module setup (Coulomb, DFTD3)
- Neighbor list computation and management
- Input preprocessing and output postprocessing
- Batching and periodic boundary conditions (PBC)

For LR module math and behavior, see [long_range.md](long_range.md).

## Quick Start

### Basic Inference

```python
from aimnet.calculators import AIMNet2Calculator

calc = AIMNet2Calculator("aimnet2")
result = calc({
    "coord": coords,    # (N, 3)
    "numbers": numbers, # (N,)
    "charge": 0.0,
})
energy = result["energy"]
```

### With Forces

```python
result = calc(data, forces=True)
forces = result["forces"]  # (N, 3)
```

### Periodic Systems

```python
calc.set_lrcoulomb_method("dsf", cutoff=15.0)
result = calc({
    "coord": coords,
    "numbers": numbers,
    "charge": 0.0,
    "cell": cell,  # (3, 3)
}, forces=True, stress=True)
```

## Batched sparse neighbor matrices (mode 2)

Mode 2 represents several padded systems in one tensor. Coordinates, atomic numbers, and features have shape `(B, N, ...)`, where `B` is the number of systems and `N` is the padded atom capacity. Each system reserves its final atom slot as a dummy (`numbers[:, -1] == 0`); any additional zero-number atoms form a contiguous tail.

Neighbor indices are global: atom `j` in system `b` is `b*N + j`. The sentinel is `B*N`, and valid neighbors must precede the sentinel tail in every center row. A neighbor that targets a padded atom is also excluded and belongs to that tail. The primary and long-range matrices use the same representation:

```python
nbmat.shape == (B, N, M)
nbmat[b, i, k] == b * N + j       # valid neighbor
nbmat[b, i, k] == B * N           # excluded slot
```

Periodic mode 2 uses full three-dimensional cells. A `(B, 3, 3)` tensor gives each system its own cell; a single `(3, 3)` or `(1, 3, 3)` cell is broadcast to every system of the batch, the same way a `(3,)` `pbc` is. `pbc` is optional when a cell is supplied; if present, all three components must be true (partial or mixed periodicity is a content error, see the error semantics below). Each periodic neighbor matrix must have aligned integral lattice coefficients in `shifts.shape == (B, N, M, 3)`. Coordinates must be finite in every row, dummy rows included: they reach the periodic kernels with zero charge, and a non-finite dummy coordinate would still poison the Ewald structure factor. A system may consist of dummy rows only (a batch padded to a static size, for example); it contributes zero energy and does not influence the parameters estimated for the other systems. It must still carry a non-singular cell, so copy a real system's cell into the placeholder slot: a zero cell has no reciprocal lattice and would poison that system's energy and stress with `nan`, and it is rejected. Prefer a real cell over an artificially large one, since the batch shares one k-vector set sized from the largest cell. Ewald estimates its splitting parameter and k-space cutoff per system and PME one shared parameter set per batch, both from the real atoms only, so a system's energy does not depend on how much padding its batch carries and matches the flat evaluation to rounding (for PME the flat reference is the same batch of systems, because its parameters are shared across a batch in both layouts). Energy, forces, stress, and Hessian requests preserve the 3D execution path; Hessians select only real atoms and return `(R, 3, R, 3)` per system, where `R` excludes the padded tail (without an explicit `nbmat`, a padded batch returns the [caller's layout](#zero-padding) instead). Batched Hessians stack when all systems have the same `R`, otherwise they return a list. Slab and mixed-periodicity inputs are not supported yet.

All four periodic long-range producers—DSF, DFT-D3, Ewald, and PME—use the same global indices and aligned shifts. Their periodic neighbor lists must represent each physical interaction symmetrically: if an edge uses shift `s`, the reverse edge must use the opposite shift `-s`. A directed or half neighbor list is not a valid input for these long-range observables. A full-observable request can be made directly:

```python
result = calc(
    {
        "coord": coord_batch,      # (B, N, 3), final atom padded
        "numbers": numbers_batch,  # (B, N)
        "charge": charges,
        "cell": cells,             # (B, 3, 3)
        "nbmat": nbmat_sr,             # (B, N, M_sr), global indices, model cutoff
        "shifts": shifts_sr,           # (B, N, M_sr, 3)
        "nbmat_lr": nbmat_lr,          # (B, N, M_lr), built at calc.cutoff_lr
        "shifts_lr": shifts_lr,
        "nbmat_coulomb": nbmat_coulomb,  # (B, N, M_c), built at the Ewald/PME real-space cutoff
        "shifts_coulomb": shifts_coulomb,
        "cutoff_coulomb": r_c,         # lets the calculator check that cutoff
        "nbmat_dftd3": nbmat_lr,       # may alias another list built at a sufficient cutoff
        "shifts_dftd3": shifts_lr,
    },
    forces=True,
    stress=True,
    hessian=True,
)
```

Calculator results from an explicit mode-2 Hessian split retain the singleton system axis for each recursive subsystem (for example, energy `(B, 1)` and forces `(B, 1, N, 3)`). This preserves the existing mode-2 collection behavior; the Hessian itself contains only real atoms.

**Coulomb neighbor-list cutoff.** In mode 2 the calculator builds no neighbor lists, so the caller also owns the real-space cutoff of the Ewald/PME sum. The kernels evaluate the damped real-space term over exactly the pairs in `nbmat_coulomb`, while the splitting parameter is estimated for a real-space cutoff of `r_c = sqrt(-2 ln ε) · (V² / N_real)^(1/6) / sqrt(2π)` per system (`ε` is `ewald_accuracy`, `V` the cell volume, `N_real` the number of real atoms). A `nbmat_coulomb` built with a shorter cutoff truncates the real-space sum silently, and the cost rises steeply with density. Aliasing the model's short-range list into it leaves an isolated small molecule within a few meV, but at `ewald_accuracy=1e-6` it costs of order 1 eV in energy and 0.1 eV/A in forces for a 64-molecule water box, which is far above any geometry-optimization or dynamics tolerance. Because `r_c` grows as `(V² / N_real)^(1/6)`, a dilute system needs a long list: a 4-atom ion in a 12 A cell asks for about 20 A, wider than the cell itself, so the list must carry several periodic images of the same pair. A minimum-image neighbor builder cannot satisfy that; `AdaptiveNeighborList` and ASE can. Build `nbmat_coulomb`/`shifts_coulomb` with a cutoff of at least the largest `r_c` in the batch (`nvalchemiops.torch.interactions.electrostatics.estimate_ewald_parameters` and `estimate_pme_parameters` return it as `real_space_cutoff`), and pass that cutoff as `cutoff_coulomb`: the calculator then warns when it is shorter than the estimate. The check follows whichever list the Coulomb sum resolved to, so a caller who supplies only `nbmat_lr` declares `cutoff_lr` instead. Leaving the cutoff undeclared also warns, because an unchecked list is the case this trap actually reaches. The short-range list, `nbmat_lr`, and `nbmat_dftd3` keep their own cutoffs (the model cutoff, `cutoff_lr`, and the DFT-D3 cutoff).

Legacy local matrices can be converted when their exclusions are already tail-packed:

```python
from aimnet import nbops

nbmat_global = nbops.convert_mode2_local_to_global(
    nbmat_local,
    padding_mask=padding_mask,
)
```

The helper does not reorder slots. If exclusions are interleaved, the producer must repack both the neighbor matrix and its aligned shifts together; moving indices alone would assign the wrong periodic image. This is an intentional API break for callers that previously supplied local 3D mode-2 indices.

Mode-2 input is validated before any neighbor tensor is narrowed or handed to a kernel: index bounds, per-system ownership, packed sentinel tails, shift alignment, finite coordinates, and the dummy-row layout. A plain evaluation validates once: the calculator validates its converted batch and marks it so the model's `prepare_input` does not repeat the work (the mark never reaches the caller's dict). A standalone model validates on every call. A Hessian request on a batch validates the batch once before splitting it and each subsystem once more in its own evaluation. Layout errors that need no tensor read (a wrong rank, dtype, or shape) raise `ValueError` in eager code; inside a `fullgraph=True` trace they surface as the compiler's error instead. Content errors depend on where they are detected: eager CPU raises `ValueError`; CUDA and any `torch.compile` trace queue a device-side assertion that raises `RuntimeError` without a host synchronization, and on CUDA the assertion poisons the context, so restart the CUDA process after a validation failure there. The calculator checks the coordinates of real atoms and the cell for [non-finite values](#non-finite-input) first and raises `ValueError` for those on CUDA too. Partial or mixed periodicity is a content error and follows the same rule.

### Changing Coulomb Methods

```python
calc.set_lrcoulomb_method("dsf", cutoff=15.0, dsf_alpha=0.2)

calc.set_lrcoulomb_method("ewald")

calc.set_lrcoulomb_method("pme")

calc.set_lrcoulomb_method("simple")
```

## Constructor

```python
AIMNet2Calculator(
    model: str | nn.Module = "aimnet2",
    nb_threshold: int = 120,
    needs_coulomb: bool | None = None,
    needs_dispersion: bool | None = None,
    device: str | None = None,
    compile_model: bool = False,
    compile_kwargs: dict | None = None,
    cache_static: bool = False,
    train: bool = False,
    deterministic: bool = False,
    ensemble_member: int = 0,
    revision: str | None = None,
    token: str | None = None,
    *,
    model_import_paths: Collection[str] | None = None,
    model_import_mode: Literal["extend", "replace", "unsafe"] = "extend",
    inference_kernels: bool = False,
    cuda_graph: bool | None = False,
)
```

### Parameters

#### `model`

Model to use for inference.

| Type | Behavior |
| --- | --- |
| `str` (registry name) | Loads from model registry (e.g., `"aimnet2"`), downloading if needed |
| `str` (file path) | Loads from `.pt` (v2) or `.jpt` (v1 legacy) file if the path exists |
| `str` (HF repo ID) | Loads from Hugging Face Hub (e.g., `"isayevlab/aimnet2-wb97m-d3"`); requires `aimnet[hf]` |
| `str` (local HF dir) | Loads from a local directory with `config.json` + `ensemble_N.safetensors` |
| `torch.nn.Module` | Uses provided module directly |

For Hugging Face sources, see [Model family](tutorials/hugging_face.md#model-family) for how the family and its defaults, such as the DFT-D3 correction of `aimnet2-rxn`, are determined.

For `torch.nn.Module`, metadata is read from `model.metadata` attribute if available (v2 models).

### Custom serialized models

Direct local v2 files and complete Hugging Face repositories can extend or replace the trusted model-YAML import paths, or use unsafe loading for locally trusted artifacts. See [Model YAML import policy](model_format.md#model-yaml-import-policy) for the default allowlist, modes, examples, and security boundaries.

Model weights load on CPU before the completed model moves to the requested device once. Missing real state-dict keys are fatal; unexpected keys warn for direct custom/HF artifacts and fail for registry artifacts. Known migration keys remain filtered.

For a legacy TorchScript file, use `AIMNet2Calculator.from_legacy_jit()` when you want the trusted-code boundary to be explicit:

```python
calc = AIMNet2Calculator.from_legacy_jit("trusted-model.jpt", device="cpu")
```

#### `nb_threshold`

Threshold for batching/flattening decisions. Default: `120`.

The calculator uses two input modes:

1. **Fully connected (mode 0)**: 3D batched input for coordinates `(num_mols, num_atoms, 3)` with all-pairs interactions (dense O(N²)). Fast on GPU for small systems.
2. **Flattened + neighbor lists (mode 1)**: 2D input for coordinates `(num_atoms, 3)` with `mol_idx` and neighbor lists (sparse O(N)). Used for large systems, CPU execution, and periodic systems.

| Condition | Behavior | Complexity |
| --- | --- | --- |
| `N > nb_threshold` | If input is mode 0 (3D), flatten to mode 1 (2D with `mol_idx`) | O(N) linear |
| `device == "cpu"` | If input is mode 0 (3D), always flatten to mode 1 | O(N) linear |
| `N < nb_threshold` and CUDA | Keep mode 0 (3D) | O(N²) fully connected |

This affects memory usage and performance for batched inference. The mode=0 path uses a fully connected graph (all-pairs interactions), which scales as O(N²) but is fast for GPU. The mode=1 path uses neighbor lists, which scale linearly with system size. Fully connected mode is not used for periodic systems; PBC inputs always go through neighbor lists.

#### `needs_coulomb`

Whether to attach external Coulomb module.

| Value            | Behavior                                    |
| ---------------- | ------------------------------------------- |
| `None` (default) | Determined from model metadata              |
| `True`           | Force external Coulomb (overrides metadata) |
| `False`          | No external Coulomb (overrides metadata)    |

Only affects v2 format models. Legacy JIT models have embedded Coulomb. `False` may explicitly disable an otherwise valid external Coulomb correction; it does not make structurally inconsistent metadata valid. `True` is rejected for `coulomb_mode="full_embedded"`. For a valid `coulomb_mode="none"` model with Coulomb explicitly enabled and no stored SR parameters, the external module uses `rc=4.6` Å and `envelope="exp"`.

#### `needs_dispersion`

Whether to attach external DFTD3 module.

| Value            | Behavior                                  |
| ---------------- | ----------------------------------------- |
| `None` (default) | Determined from model metadata            |
| `True`           | Force external DFTD3 (overrides metadata) |
| `False`          | No external DFTD3 (overrides metadata)    |

Only affects new-format models. `False` may explicitly disable external dispersion when the artifact is structurally valid. `True` requires complete `s8`, `a1`, and `a2` parameters and is rejected when D3TS is already embedded.

#### `device`

Device to run the model on.

| Value            | Behavior                                      |
| ---------------- | --------------------------------------------- |
| `None` (default) | Auto-detect: uses CUDA if available, else CPU |
| `"cuda"`         | Force CUDA device                             |
| `"cpu"`          | Force CPU device                              |
| `"cuda:N"`       | Specific CUDA device (e.g., `"cuda:1"`)       |

#### `compile_model`

Whether to compile the model with `torch.compile()` for faster inference.

| Value             | Behavior                             |
| ----------------- | ------------------------------------ |
| `False` (default) | No compilation                       |
| `True`            | Compile model with `torch.compile()` |

Compilation adds overhead on first call but speeds up subsequent calls. Useful for MD trajectories, geometry optimizations, or repeated evaluations. Compilation always uses `fullgraph=True`; passing `fullgraph=False` in `compile_kwargs` is rejected. Legacy TorchScript `.jpt` models do not support this option. Hessian and Hessian-vector-product requests use the original eager model while ordinary compiled evaluations continue to share that model's parameters and state.

`compile_model` and `cuda_graph` are independent options, both disabled by default. Set `cuda_graph=False` for an unambiguous regular or compile-only comparison. See [CUDA-Graph Inference](cuda_graph.md) for the execution modes and their measurement boundaries.

#### `cuda_graph`

Enable CUDA-graph replay for supported repeated inference layouts with `True`. The default is `False`, so constructing a calculator does not implicitly select graph capture. Explicit `None` delegates selection to `AIMNET_CUDA_GRAPH`: only `1`, `true`, `yes`, or `on` enables it (case-insensitive). Explicit booleans override the environment. CPU and unsupported models/calls use the regular path, and CPU or disabled calculators do not import the graph backend. No training, stress, Hessian, or input-gradient calculation is accelerated by this option. Requested replay that cannot apply (CPU, `deterministic=True`, `mol_idx`/`cell`/`nbmat` input, unsupported models, `nvalchemi-toolkit-ops<0.5.0`, ...) warns once per calculator and reason and uses the regular path. With `compile_model=True`, replayed calls run the eager model, not the compiled forward. `calc.clear_cuda_graphs()` releases the captured graphs and their memory pool. See [CUDA-Graph Inference](cuda_graph.md) for supported models, capture and memory costs, fallback, and mutation constraints.

#### `inference_kernels`

Opt into first-order inference kernels on CUDA with `True`. The default is `False`. Eligible regular eager and CUDA-graph calls use the same kernels, so this option can be evaluated independently of graph replay. There are two sets:

- **Kernels on blocks of atoms** evaluate stock closed-shell AIMNet2 models of the released size: `aimnet2`, `aimnet2-b973c`, `aimnet2-2025` and `aimnet2-pd`, but not `aimnet2-rxn`, which has further output heads. Four atoms share one neighbor list, and distances and radial functions are computed where they are used, so neither per-pair arrays nor a neighbor matrix are stored. They cover non-periodic energy and force requests with full Coulomb and DFT-D3 (or without either), and need `warp-lang>=1.16`, but not Triton. The energy head must output one scalar per atom. For [DFT-D3](long_range.md#dftd3), the kernels retain small interpolation weights omitted by the default backend; energies and forces can differ slightly. In regular calls, a subclass that replaces a step of the evaluation, such as `prepare_input` or `make_nbmat`, keeps the other kernels; CUDA-graph replays never call these steps.
- **AEV/ConvSV and streaming full-Coulomb kernels** serve other models, such as open-shell ones, and finite Coulomb cutoffs. In regular calls, the AEV/ConvSV kernels need `[B, N, 3]` input with `N <= nb_threshold`, and the streaming kernel needs full Coulomb and input without padding or `mol_idx`. The Triton kernels among them need compute capability 8.0 or newer; older GPUs use the equivalent PyTorch expressions.

The option has no effect on calls with a `cell` or a caller-provided `nbmat`, nor on compile-only calls, which retain their compiled path (warned once). Training, stress and Hessian requests, input tensors that require gradients, and `deterministic=True` use the appropriate regular implementations. See the independent comparison modes in [CUDA-Graph Inference](cuda_graph.md).

#### `compile_kwargs`

Additional keyword arguments to pass to `torch.compile()`. Default is `None`.

```python
# Example: use reduce-overhead mode for lower latency
calc = AIMNet2Calculator(
    "aimnet2", compile_model=True, cuda_graph=False,
    compile_kwargs={"mode": "reduce-overhead"},
)
```

See [torch.compile documentation](https://pytorch.org/docs/stable/generated/torch.compile.html) for available options.

#### `cache_static`

Opt-in cache for exact repeated static CUDA inputs. Default: `False`.

When enabled, the calculator can reuse calculator-built neighbor matrices and detached external DFTD3 energy/force terms for repeated calls with the same resident CUDA `coord` and `numbers` tensors. The cache key tracks tensor identity, storage pointer, shape, stride, and PyTorch's tensor version counter, so ordinary in-place coordinate or species changes invalidate the cache.

Charge and multiplicity are intentionally not part of this geometry cache key. This allows same-geometry property grids, for example AIMNet2-NSE or cDFT-style calculations over different charge or multiplicity settings, to reuse geometry-dependent work while the model still recomputes charge-dependent outputs.

The cache is bypassed for CPU inputs, periodic inputs, Hessian calls, stress calls, training mode, caller-provided `mol_idx`, caller-provided `nbmat`, and host/NumPy inputs that are copied to CUDA inside the calculator. It is also bypassed for calls evaluated on blocks of atoms (`inference_kernels=True`), which build no neighbor matrix. It does not cache model outputs, Coulomb terms, or moving-geometry neighbor lists.

```python
calc = AIMNet2Calculator("aimnet2", device="cuda", nb_threshold=0, cache_static=True)
result_q0 = calc({"coord": coord_cuda, "numbers": numbers_cuda, "charge": 0.0}, forces=True)
result_q1 = calc({"coord": coord_cuda, "numbers": numbers_cuda, "charge": 1.0}, forces=True)
```

#### `train`

Whether to put the model in training mode. Default: `False`.

| Value | Behavior |
| --- | --- |
| `False` (default) | Inference mode: model set to `.eval()`, all parameters set to `requires_grad_(False)` |
| `True` | Training mode: model set to `.train()`, parameters keep `requires_grad` |

For ordinary energy/force/charge inference (including external autograd through the calculator), leave this `False`. Set `True` only when using the calculator inside a training loop where model parameters need gradients.

#### `deterministic`

Make repeated identical evaluations give bitwise-identical energies and forces on CUDA, without PyTorch's process-wide deterministic mode. Default: `False`.

The default CUDA kernels accumulate pairwise terms and per-atom gradients with atomic adds, so repeated identical evaluations differ at the float32 rounding level (~1e-7 eV in energies). That noise is physically negligible but is amplified chaotically by iterative optimizers: batched geometry optimizations from byte-identical inputs can follow different trajectories. With `deterministic=True`, external DFT-D3 (and DSF Coulomb) take their differentiable pure-torch paths instead of the atomics-based nvalchemiops CUDA kernels, and the reductions described below take fixed-order forms, so identical inputs give bitwise-identical energies and forces on the same machine and build. `torch.use_deterministic_algorithms` is not needed on either layout. The exceptions are listed below.

The dense layout is used on CUDA for 3D input with at most `nb_threshold` atoms per system (default 120), no `cell`, no Hessian, and no caller-supplied `mol_idx` or `nbmat`. Everything else runs on the packed neighbor-list layout. There, `deterministic=True` sorts each row of the neighbor lists the calculator builds into a canonical order (a caller-supplied `nbmat` is used in the order given), and the backward of the Warp ConvSV kernel gathers each atom's gradient in a fixed order through a transposed copy of the neighbor list instead of accumulating it with atomic adds ([#140](https://github.com/isayevlab/aimnetcentral/issues/140)). The remaining reductions outside the Warp kernel, the per-molecule sums (`mol_sum`, charge equilibration) and the backward of the neighbor-list gathers (`get_ij`, the ConvSV `a_j` gather), use fixed-order sorted-segment sums instead of `scatter_add_` and `index_add` ([#160](https://github.com/isayevlab/aimnetcentral/issues/160)). Energies and forces are then bitwise reproducible on CUDA, including periodic inputs and forces with `train=True`. CPU evaluations always use the packed layout and take the same fixed-order sums. FP16 and BF16 inputs to these sums accumulate in FP32.

The fixed-order sums are custom autograd functions over fixed (non-differentiable) index tensors. They support reverse-mode autodiff to any order (each one's backward is the other, so the double backward of forces with `train=True` stays fixed-order) and `torch.func.vmap` over a vector-Jacobian product, as used by `calculate_hessian`. They have no forward-mode rule: `torch.func.jvp`, `jacfwd`, and `torch.func.hessian` (forward-over-reverse) through a model running with `deterministic=True` raise `NotImplementedError`; use reverse-over-reverse (`jacrev(jacrev(...))`) instead.

These parts are not covered and keep run-to-run rounding noise on CUDA even with `deterministic=True`:

- Hessians (`hessian=True`): the calculator does not build the transposed neighbor list for them, so the Warp ConvSV backward keeps its atomic adds (see the Hessian note below).
- Stress (`stress=True`) with a 3D `(B, 3, 3)` cell (including a single system passed as `(1, 3, 3)`): the per-atom gathers of each system's strain and cell by `mol_idx` keep their `index_add` / `index_put_` backward.
- Ewald and PME Coulomb (a one-time `UserWarning` fires).
- A caller-supplied batched `(B, N, M)` neighbor matrix (neighbor mode 2): its Warp ConvSV kernel has no fixed-order backward.
- A legacy TorchScript `.jpt` model, which runs its own scripted code.
- Parameter gradients with `train=True` (see the notes below).

```python
calc = AIMNet2Calculator("aimnet2", deterministic=True)
```

The fixed-order sums cost some speed on the packed layout. In one measurement on an RTX 4090 Laptop GPU, an energy-and-forces call for taxol (113 atoms, `nb_threshold=0`) took 12.2 ms with `deterministic=True` and 7.9 ms without; the extra GPU time is under 1 ms (a stable sort of each neighbor list and the segment sums), the rest is launch and autograd overhead. The fixed-order ConvSV backward costs little: the calculator rebuilds its transposed neighbor list (about 0.3 ms) on each call that can run a backward (forces, stress, `train=True`, or inputs that require grad), and in a molecular-dynamics-style loop with forces at every step this added 1 to 2% per step at 113 and 1008 atoms. The list adds less than 1 MB of memory at 5000 atoms. `deterministic=False` is unaffected.

Notes:

- Covers external D3 and `simple`/`dsf` Coulomb; Ewald/PME is not covered (above).
- The pure-torch paths materialize pairwise tensors, so for very large single systems the kernel defaults are faster; benchmark before enabling in large-system MD.
- Reproducibility holds per machine/build; a different GPU or PyTorch build still shifts results at rounding level.
- Hessians are outside the bitwise guarantee. They are built with `torch.func.vmap` over a vector-Jacobian product of the forces, and on CUDA the second-order Warp ConvSV kernels still accumulate with atomic adds, so repeated evaluations differed by about 1e-5 eV/Å² in testing, which is negligible for vibrational frequencies ([#143](https://github.com/isayevlab/aimnetcentral/issues/143)).
- Reproducibility also requires the same batch composition and order. Adding an unrelated molecule to a batch, or switching between the dense and packed layouts, changes forces at the rounding level (about 1e-6 eV/Å), and an optimizer can amplify that into a different local minimum.
- For conformer ranking, converge tightly (for example `fmax` of 1e-3 eV/Å) before ranking, and re-optimize the finalists one at a time on the dense layout (raise `nb_threshold` above the molecule size if needed; peak memory grows, roughly 3x at 128 atoms).
- The `cache_static` DFTD3 term cache does not apply in this mode.
- With `train=True`, parameter gradients are outside the bitwise guarantee; in testing on the packed layout they matched from the third call on but not on the first two.

#### `ensemble_member`

Which ensemble member to load when loading from a Hugging Face repo. Default: `0`.

Ensemble members are indexed 0–3. Only applies when `model` is a HF repo ID or a local HF-style directory (containing `config.json` + `ensemble_N.safetensors`). To evaluate several members together and get their mean and disagreement, use [`AIMNet2EnsembleCalculator`](tutorials/ensembles.md).

#### `revision`

HF repo revision (branch, tag, or commit hash) to load from. Default: `None` (latest).

Only applies when `model` is a HF repo ID.

#### `token`

HF API token for accessing private or gated repositories. Default: `None`.

Set via environment variable `HF_TOKEN` as an alternative to passing it directly.

Only applies when `model` is a HF repo ID.

#### `model_import_paths` and `model_import_mode`

These settings apply only to direct local v2 artifacts and complete Hugging Face repositories with their own `model_yaml`. Registry names, registry fallback, raw `nn.Module` inputs, and `.jpt` files reject non-default settings.

See [Model YAML import policy](model_format.md#model-yaml-import-policy) for supported paths, modes, examples, and security boundaries.

### Metadata Resolution

```
Priority: explicit flags > model metadata > no external modules
```

Artifacts are validated before these flags are applied. Direct local and complete custom Hugging Face artifacts must be structurally consistent; official registry artifacts and registry-backed HF fallbacks additionally enforce canonical action flags. The calculator then validates the effective configuration after family defaults and explicit flags are resolved. Explicit `False` values can disable external components, but cannot bypass intrinsic structural errors.

| Model Source             | Metadata Source            |
| ------------------------ | -------------------------- |
| File path (`.pt`/`.jpt`) | Loaded from file           |
| `nn.Module`              | `model.metadata` attribute |
| No metadata + no flags   | No external LR modules     |

## Properties

### `device`

Device string (e.g., `"cuda"`, `"cpu"`, `"cuda:1"`). Set via constructor parameter or auto-detected.

### `cutoff`

Short-range model cutoff in Angstroms. Typically 5.0 Å.

### `cutoff_lr`

Primary long-range cutoff reference. Used for backward compatibility with legacy models.

### `coulomb_cutoff`

Coulomb-specific cutoff distance. Tracked separately from the DFTD3 cutoff.

| Method | Value |
| --- | --- |
| `"simple"` | `inf` (all pairs), or the value given to `set_lr_cutoff()` |
| `"dsf"` | Configured cutoff (default 15.0 Å) |
| `"ewald"` | `None` (real-space cutoff estimated per call from `ewald_accuracy`) |
| `"pme"` | `None` (real-space cutoff estimated per call from `ewald_accuracy`) |

### `dftd3_cutoff`

DFTD3-specific cutoff distance. Default: 15.0 Å.

**Neighbor list behavior:**

The calculator keeps Coulomb and DFTD3 cutoffs independent. Long-range neighbor lists are:

- **Shared** when both cutoffs are finite and within 20% of each other
- **Separate** when both cutoffs are finite and differ by more than 20%
- **All pairs** for `"simple"` Coulomb (effectively no cutoff)
- **Per-call dense list (`nbmat_coulomb`/`shifts_coulomb`, also aliased to `nbmat_lr`/`shifts_lr`)** for Ewald and PME, sized to the real-space cutoff derived from `ewald_accuracy` and the cell

**Data dictionary keys:**

LR modules prefer their specific suffix, falling back to `_lr`:

- **LRCoulomb**: Tries `nbmat_coulomb` first, falls back to `nbmat_lr`
- **DFTD3/D3TS**: Tries `nbmat_dftd3` first, falls back to `nbmat_lr`

When neighbor lists are shared, all keys point to the same array.

**Modifying cutoffs:**

- `set_lr_cutoff(cutoff)`: Updates both Coulomb and DFTD3 cutoffs, including the DSF radius and the DFTD3 smoothing window (skips Ewald/PME, which manage their own real-space cutoff)
- `set_lrcoulomb_method(method, cutoff, ewald_accuracy)`: Updates Coulomb method/cutoff (and Ewald/PME accuracy)
- `set_dftd3_cutoff(cutoff)`: Updates DFTD3 cutoff only

### `has_external_coulomb`

`True` if external `LRCoulomb` module is attached. `False` for legacy models with embedded Coulomb.

### `has_external_dftd3`

`True` if external `DFTD3` module is attached. `False` for legacy models or D3TS models.

### `coulomb_method`

Current Coulomb method: `"simple"`, `"dsf"`, `"ewald"`, `"pme"`, or `None`.

Returns `None` for:

- Legacy models with embedded Coulomb
- Models without Coulomb

**Note on Ewald and PME:**

Both Ewald and PME use a per-call real-space cutoff derived from `ewald_accuracy` and the cell geometry. When either is selected, `coulomb_cutoff` is `None`; the calculator builds a dedicated dense neighbor list (`nbmat_coulomb`/`shifts_coulomb`) sized to that cutoff and aliases it to `nbmat_lr`/`shifts_lr`.

## Methods

### `eval(data, forces=False, stress=False, hessian=False)`

Main inference method. Also callable via `calculator(data, ...)`.

**Parameters:**

| Parameter | Type   | Default  | Description                             |
| --------- | ------ | -------- | --------------------------------------- |
| `data`    | `dict` | required | Input data dictionary                   |
| `forces`  | `bool` | `False`  | Compute atomic forces                   |
| `stress`  | `bool` | `False`  | Compute stress tensor (requires `cell`) |
| `hessian` | `bool` | `False`  | Compute Hessian matrix                  |

**Returns:** Dictionary with computed outputs.

**Example:**

```python
calc = AIMNet2Calculator("aimnet2")
result = calc.eval({
    "coord": coords,      # (N, 3) or (B, N, 3)
    "numbers": numbers,   # (N,) or (B, N)
    "charge": charge,     # (1,) or (B,)
}, forces=True)

energy = result["energy"]
forces = result["forces"]
charges = result["charges"]
```

### `set_lrcoulomb_method(method, cutoff=15.0, dsf_alpha=0.2, ewald_accuracy=1e-6)`

Set the long-range Coulomb method.

**Parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `method` | `str` | required | `"simple"`, `"dsf"`, `"ewald"`, or `"pme"` |
| `cutoff` | `float` | `15.0` | Cutoff for DSF method (Å). Not used for Ewald/PME. |
| `dsf_alpha` | `float` | `0.2` | Alpha parameter for DSF method |
| `ewald_accuracy` | `float` | `1e-6` | Target accuracy for Ewald and PME |

**Behavior:**

| Method     | Description                    | Coulomb cutoff          |
| ---------- | ------------------------------ | ----------------------- |
| `"simple"` | Direct Coulomb sum (all pairs) | `inf`                   |
| `"dsf"`    | Damped shifted force           | Configured cutoff       |
| `"ewald"`  | Ewald summation                | Estimated from accuracy |
| `"pme"`    | Particle Mesh Ewald            | Estimated from accuracy |

**Ewald / PME Accuracy:**

For both Ewald and PME, `ewald_accuracy` (default `1e-6`, matching the nvalchemiops default) controls the splitting parameter, real-space cutoff, and reciprocal-space resolution. The calculator estimates these per call from the cell geometry; smaller values give tighter convergence at higher cost.

**Derivative Support:**

All external Coulomb methods support inference forces/stress, force/stress losses in `train=True`, and Hessian/HVP requests. DSF routes training and Hessians through its differentiable closed-form torch path; `ewald` and `pme` keep their nvalchemiops energy in the autograd graph (nvalchemi-toolkit-ops >= 0.4.1; selecting `pme` on 0.4.0 raises `RuntimeError`), so all derivatives come from the calculator's total-energy autograd and are relaxed-charge. Global mode-2 batches (see [Batched sparse neighbor matrices (mode 2)](#batched-sparse-neighbor-matrices-mode-2)) support the same observables on the 3D execution path; their Hessians select real atoms.

See [Long-Range Methods → Derivative Support](long_range.md#derivative-support) for details.

**Notes:**

- Updates external `LRCoulomb` module if present
- Automatically updates neighbor lists
- Issues warning for legacy models (no effect)
- Auto-switches to `"dsf"` when PBC is detected with `"simple"` method (see PBC notes below)
- Ewald/PME require `cell` to be present in input; otherwise raises `ValueError`

**Example:**

```python
calc = AIMNet2Calculator("aimnet2")
calc.set_lrcoulomb_method("dsf", cutoff=12.0, dsf_alpha=0.20)
calc.set_lrcoulomb_method("ewald", ewald_accuracy=1e-6)
calc.set_lrcoulomb_method("pme", ewald_accuracy=1e-6)
```

### `set_lr_cutoff(cutoff)`

Set the unified long-range cutoff for all LR modules.

**Parameters:**

| Parameter | Type | Description |
| --- | --- | --- |
| `cutoff` | `float` | Cutoff distance (Å) for the LR neighbor lists and the external modules that read them; must be positive |

**Notes:**

- Updates both Coulomb and DFTD3 cutoffs, with the same effect as the two specific setters
- With DSF, the cutoff radius of the DSF potential changes too. DSF needs a finite cutoff, so `inf` raises `ValueError`
- The DFTD3 smoothing window moves to end at the new cutoff and keeps its width as a fraction of the cutoff, for example one set with `set_dftd3_cutoff(..., smoothing_fraction=0.1)`
- With `"simple"`, a finite cutoff leaves out the Coulomb pairs beyond it only for inputs evaluated with neighbor lists, and `inf` includes all pairs again. A dense `(B, N, 3)` batch on CUDA with `N` up to `nb_threshold` keeps all Coulomb pairs, and only its DFTD3 range changes
- With `"simple"`, a periodic input is still evaluated with DSF at its default cutoff of 15 Å; call `set_lrcoulomb_method("dsf", cutoff=...)` to choose it
- With `inf`, dispersion (external or embedded in the model) keeps a finite cutoff: its present one, or the default of 15 Å if that is larger
- Ewald and PME ignore this cutoff (they manage their own real-space cutoff)
- Modules embedded in the model cannot be changed. A warning is given if an embedded DSF Coulomb or DFTD3 module has a cutoff larger than the new one. Other embedded long-range terms (`"simple"` Coulomb, learned D3TS) lose the pairs beyond the new cutoff, wherever neighbor lists are used, without a warning
- Automatically rebuilds neighbor lists

**Example:**

```python
calc = AIMNet2Calculator("aimnet2")
calc.set_lr_cutoff(20.0)  # Updates both Coulomb and DFTD3 cutoffs
```

### `set_dftd3_cutoff(cutoff=None, smoothing_fraction=None)`

Set DFTD3 cutoff and smoothing.

**Parameters:**

| Parameter            | Type   | Default | Description |
| -------------------- | ------ | ------- | ----------- | ------------------------------------------ |
| `cutoff`             | `float | None`   | `15.0`      | Cutoff distance (Å)                        |
| `smoothing_fraction` | `float | None`   | `0.2`       | Fraction of cutoff used as smoothing width |

**Notes:**

- Only updates smoothing parameters for external DFTD3 modules
- Always updates neighbor list cutoffs used by the calculator
- For legacy models with embedded DFTD3, the embedded module’s smoothing parameters do not change, but the neighbor list cutoff provided by the calculator can still change dispersion behavior

**Example:**

```python
calc = AIMNet2Calculator("aimnet2")
calc.set_dftd3_cutoff(cutoff=20.0, smoothing_fraction=0.25)  # smoothing from 15A to 20A
```

## Input Format

### Required Keys

| Key       | Type      | Shape                   | Description            |
| --------- | --------- | ----------------------- | ---------------------- |
| `coord`   | `float32` | `(N, 3)` or `(B, N, 3)` | Atomic coordinates (Å) |
| `numbers` | `int64`   | `(N,)` or `(B, N)`      | Atomic numbers         |
| `charge`  | `float32` | `(1,)` or `(B,)`        | Molecular charge(s)    |

### Optional Keys

| Key | Type | Shape | Description |
| --- | --- | --- | --- |
| `mult` | `float32` | `(B,)` | Multiplicity |
| `mol_idx` | `int64` | `(N,)` | Nonnegative system index per atom, atoms listed system by system in ascending order |
| `cell` | `float32` | `(3, 3)`, `(1, 3, 3)`, or `(B, 3, 3)` | Unit cell vectors; a single cell is shared by every system |
| `pbc` | `bool` | `(3,)` or `(B, 3)` | Periodic directions, shared or per system (mode 2 requires all three) |
| `nbmat` | signed int | `(N, max_nb)` or `(B, N, M)` | Pre-computed neighbor matrix; 3D means global mode 2 |
| `nbmat_lr` | signed int | `(N, max_nb)` or `(B, N, M)` | Long-range neighbor matrix |
| `nbmat_coulomb` | signed int | `(N, max_nb)` or `(B, N, M)` | Coulomb neighbor matrix (Ewald/PME real-space cutoff) |
| `nbmat_dftd3` | signed int | `(N, max_nb)` or `(B, N, M)` | DFT-D3 neighbor matrix |
| `nb_pad_mask` | `bool` | `(N, max_nb)` | Optional padding mask for `nbmat` |
| `nb_pad_mask_lr` | `bool` | `(N, max_nb)` | Optional padding mask for `nbmat_lr` |
| `shifts` | `float32` | `(N, max_nb, 3)` or `(B, N, M, 3)` | Integral lattice coefficients for `nbmat`, contracted with `cell`; not Cartesian displacements |
| `shifts_lr` | `float32` | `(N, max_nb, 3)` or `(B, N, M, 3)` | Integral lattice coefficients for `nbmat_lr` |
| `shifts_coulomb` | `float32` | `(N, max_nb, 3)` or `(B, N, M, 3)` | Integral lattice coefficients for `nbmat_coulomb` |
| `shifts_dftd3` | `float32` | `(N, max_nb, 3)` or `(B, N, M, 3)` | Integral lattice coefficients for `nbmat_dftd3` |
| `cutoff_lr` | `float32` | `(1,)` | Cutoff in A that `nbmat_lr` was built with; checked when the Coulomb sum falls back to the `_lr` list |
| `cutoff_coulomb` | `float32` | `(1,)` | Cutoff in A that `nbmat_coulomb` was built with; the calculator warns when it is below the Ewald/PME estimate |
| `cutoff_dftd3` | `float32` | `(1,)` | Cutoff in A that `nbmat_dftd3` was built with (informational; no consumer reads it yet) |

### Input Conversion

The calculator automatically converts:

- NumPy arrays → PyTorch tensors
- Python lists → PyTorch tensors
- Scalar tensors → Shape `(1,)`
- All tensors → Correct dtype and device

Any keys not listed in required/optional tables are ignored during input conversion.

### Non-finite Input

NaN or infinite coordinates raise `ValueError` in `eval`, its wrappers, and `hessian_vector_product`. Without the check such an atom would drop out of every neighbor list, and the energy and forces would be finite and wrong. The error names the atoms by their position in the input. The one exception is a call answered by [CUDA-graph replay](cuda_graph.md#non-finite-coordinates) (`cuda_graph=True`), which returns NaN energy, forces, and charges for the affected structure instead of raising. A non-finite `cell` raises as well. The check does not depend on `validate_species`. Zero-number padding may have any coordinates, as described below, and a structure made only of padding may have any cell of its own. `extract_features` is stricter and also refuses non-finite padding coordinates. A non-finite `charge` does not raise in `eval`: the energy, charges, and forces of that structure are `nan`, and in a batch those of other structures can be as well.

### Zero Padding

Atoms with `numbers == 0` are padding, so structures of different sizes can share one `(B, N, 3)` batch. Padding is also accepted in a single `(N, 3)` structure and in flat `mol_idx` input. It may sit anywhere in a structure, in any amount and with any coordinates (including `NaN`), and it never affects the real atoms: a padded structure gives the same result as the structure alone, on CPU and CUDA, with or without a cell.

```python
result = calc({
    "coord": coord,      # (2, 3, 3)
    "numbers": torch.tensor([[8, 1, 1], [8, 1, 0]]),  # water and hydroxide
    "charge": torch.tensor([0.0, -1.0]),
}, forces=True)
result["forces"]  # (2, 3, 3), zeros in the last row of the second structure
```

- **Outputs keep the caller's layout.** `charges`, `spin_charges`, and `forces` are zero at padding. The Hessian of one structure is `(N, 3, N, 3)` with zero rows and columns at padding, and a padded `(B, N, 3)` batch returns a stacked `(B, N, 3, N, 3)` tensor, like an unpadded batch. `hessian_vector_product` takes one row per input atom, `(N, 3)`, ignores the padding rows, and returns zeros there. Remove the padding rows and columns before diagonalizing a padded Hessian; otherwise each padding atom adds three zero eigenvalues.
- **A structure made only of padding** returns zero energy, stress, and per-atom outputs, whatever its `charge` entry and cell. This allows batches of a fixed size. Gradients with respect to its inputs are zero, also when no structure of the input has a real atom. Such structures are left out before the packed model call, so with `compile_model=True`, batches whose number of non-empty structures varies can compile additional graphs. Unless every structure shares one value, a structure made only of padding still needs its own entry in `charge`, `mult`, `cell`, and `pbc`.
- **Flat `mol_idx` input:** padding rows may carry any valid system index. The number of systems is the largest index of any row plus one, so a system tagged only by padding rows keeps its place in the per-system outputs, and so does an index that no row uses (in a Hessian request its per-atom outputs are empty tensors; an Ewald or PME evaluation of unpadded input needs an atom for every index). A `mol_idx` of the wrong length, negative indices, real atoms that are not in ascending system order, and per-system inputs of the wrong length raise `ValueError`, with or without `hessian=True`.

A caller-supplied `nbmat` follows its own contract instead. In [mode 2](#batched-sparse-neighbor-matrices-mode-2) the caller marks the padding, which must be a contiguous tail with finite coordinates, and the Hessian covers the real atoms only: `(R, 3, R, 3)` per system. A flat (mode 1) `nbmat` has one row per atom plus a final row for a dummy atom. Pass either the `N` real atoms with `N + 1` rows, and the calculator adds the dummy atom, or `N + 1` atoms whose last one has `numbers == 0`. A zero-number atom in any other row, or lists without the dummy row, raise `ValueError`: the lists refer to the caller's rows, so padding cannot be dropped from them. Input on the CPU is checked on every call. A CUDA `numbers` tensor is checked again only after it changes; mutations through `.data`, raw pointers, or external kernels can bypass its version counter and are not detected, so pass a new tensor after such a change. A Hessian request for several `mol_idx` systems builds new lists for each system and so accepts padding anywhere.

### Autograd Graph Preservation

When `coord` is passed as a PyTorch tensor with `requires_grad=True`, the calculator preserves the full autograd graph from `coord` to the output energy. This allows external higher-order differentiation — for example, computing a Hessian via `torch.autograd.functional.hessian()` without using the built-in `hessian=True` flag:

```python
import torch
from aimnet.calculators import AIMNet2Calculator

calc = AIMNet2Calculator("aimnet2")
numbers = torch.tensor([[8, 1, 1]])
charge = torch.tensor([0.0])

coords = torch.tensor([[0.0, 0.0, 0.1], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]])

def energy_fn(x):
    out = calc({"coord": x.unsqueeze(0), "numbers": numbers, "charge": charge}, forces=False)
    return out["energy"][0]

H = torch.autograd.functional.hessian(energy_fn, coords)  # shape (N, 3, N, 3)
```

!!! note "Use `forces=False` for external Hessians"

    When computing higher-order derivatives from outside the calculator, pass `forces=False`. Requesting `forces=True` triggers an internal backward pass that frees intermediate activations, preventing a second differentiation through the graph.

!!! note "Long-range backends and external differentiation"

    Every long-range backend keeps its energy in the autograd graph for higher-order differentiation: DSF routes through its differentiable torch path, and Ewald/PME (nvalchemi-toolkit-ops >= 0.4.1) are energy-graph-only, so external `torch.autograd.functional.hessian` captures the complete relaxed-charge Coulomb Hessian.

When `coord` does **not** have `requires_grad=True` (the default), inputs are detached as before — optimization loops that call the calculator repeatedly incur no graph accumulation overhead.

## Output Format

`energy`: `(1,)` or `(B,)`, total energy per molecule.

`charges`: `(N,)` or `(B, N)`, atomic partial charges.

`forces`: `(N, 3)` or `(B, N, 3)`, when requested.

`stress`: `(3, 3)` or `(B, 3, 3)`, when requested.

`hessian`: `(N, 3, N, 3)` or `(B, N, 3, N, 3)`, with zero rows and columns at [zero padding](#zero-padding); one tensor per system in a list for `mol_idx` input. An explicit mode-2 batch returns `(R, 3, R, 3)` per system over its real atoms.

**Notes:**

- `forces` requires `forces=True` in `eval()`
- `stress` requires `stress=True` and `cell` in input
- `hessian` requires `hessian=True`; explicit batched mode 2 supports stacked or ragged per-system results

## Batching and Neighbor Modes

The calculator chooses between dense and sparse execution based on system size and device. The goal is to keep small GPU workloads fast while keeping large or CPU workloads linear in memory.

### Dense Mode (O(N²))

- **When**: `N < nb_threshold` **and** CUDA is available
- **Input**: 3D batched `(B, N, 3)`
- **Behavior**: No neighbor list; the model uses a fully connected graph
- **Tradeoff**: Fast on GPU for small molecules, but quadratic memory

### Sparse Mode (O(N))

- **When**: `N > nb_threshold` **or** CPU execution
- **Input**: Flattened 2D `(N_total, 3)` with `mol_idx`
- **Behavior**: Adaptive neighbor lists limit interactions to within `cutoff`
- **Tradeoff**: Linear memory with a small overhead for neighbor list construction

### Mode 2: Batched Sparse (manual)

- **Input**: 3D batched `(B, N, 3)` plus 3D neighbor matrix `(B, N, max_nb)`
- **Note**: Supported by the model, but not selected automatically. Use this mode by supplying a 3D `nbmat` explicitly.

### Choosing the Right Mode

The calculator automatically selects between two execution modes:

**Mode 0 (Dense, O(N²) fully connected):** Every atom interacts with every other atom in an all-to-all manner. No neighbor list is constructed. This mode is only used for **batches of small molecules with the same number of atoms on GPU**. Specifically:

- Input must be 3D batched coordinates (B, N, 3)
- N ≤ nb_threshold (default 120 atoms per molecule)
- CUDA device available
- No periodic boundary conditions

In this case, the O(N²) fully connected approach is more efficient than constructing neighbor lists.

**Mode 1 (Sparse, O(N) with neighbor lists):** Uses adaptive neighbor lists to limit interactions to atoms within cutoff distance. This mode is used in all other cases:

- Periodic boundary conditions (required for periodic images)
- CPU execution
- Large systems (N > nb_threshold)
- Variable-sized molecules

**Key Takeaways:**

- PBC always requires neighbor lists (Mode 1)
- CPU always uses neighbor lists (Mode 1)
- Small batched molecules on GPU use fully connected (Mode 0)
- Large systems use neighbor lists (Mode 1)

### Flattening Logic

For 3D batched inputs, `AIMNet2Calculator` decides whether to flatten based on `nb_threshold`:

```python
# nb_threshold default is 120
if device == "cpu" or max_atoms > nb_threshold:
    # FLATTEN -> Mode 1 (Sparse)
    # Computes neighbor list
else:
    # KEEP 3D -> Mode 0 (Dense)
    # Implicit all-pairs
```

## Periodic Boundary Conditions (PBC)

### Input Requirements

```python
data = {
    "coord": coords,
    "numbers": numbers,
    "charge": charge,
    "cell": cell,  # (3, 3) or (num_systems, 3, 3)
}
```

### Behavior

1. Coordinates wrapped into unit cell via `move_coord_to_cell()`
2. Neighbor lists include periodic image shifts
3. Coulomb method auto-switches to `"dsf"` if `"simple"` (with warning). For legacy JIT models the embedded Coulomb method cannot be changed at runtime; the warning indicates that only the calculator’s external setting was updated.
4. Several periodic systems can be evaluated in one call, as a `(B, N, 3)` batch, as flat `mol_idx` input, or as a global mode-2 batch (see [Batched sparse neighbor matrices](#batched-sparse-neighbor-matrices-mode-2)). They share one cell and one `pbc` or have one row each, also with `hessian=True`, which evaluates every system with its own cell and `pbc`

### Coulomb Method for PBC

| Initial Method                | Action                              |
| ----------------------------- | ----------------------------------- |
| `"simple"`                    | Auto-switch to `"dsf"` with warning |
| `"dsf"` / `"ewald"` / `"pme"` | No change                           |

## Neighbor List Management

### Adaptive Neighbor Lists

The calculator uses `AdaptiveNeighborList` for automatic buffer management in **Mode 1**:

- **Initial sizing**: Based on density estimate and cutoff
- **Overflow handling**: Increases buffer by 1.5x and retries
- **Underutilization**: Shrinks if utilization < 2/3 of target (hysteresis)
- **Minimum buffer**: 16 neighbors
- **Memory alignment**: Rounded to multiples of 16

### Neighbor List Format and Padding

- Neighbor lists are stored as integer matrices `nbmat` with shape `(N_total, max_neighbors)`.
- Each row contains neighbor indices for a single atom.
- Rows are padded with a dummy index (typically `N_total`) when an atom has fewer neighbors than `max_neighbors`.
- Direct flat `nb_mode=1` module inputs must include a final padding atom. That atom should have `numbers[-1] == 0`, `charges[-1] == 0`, and invalid neighbor entries should point to its index.
- The buffer grows on overflow (×1.5) and shrinks when utilization drops well below target, which helps performance remain stable as density changes.

### Module Suffix Fallback

LR modules prefer their specific neighbor list key, with fallback to `_lr`:

- **LRCoulomb (simple/dsf/ewald/pme)**: Tries `nbmat_coulomb`, falls back to `nbmat_lr`
- **DFTD3/D3TS**: Tries `nbmat_dftd3`, falls back to `nbmat_lr`

**Note:** For Ewald and PME, the calculator builds a per-call dense neighbor list sized to the real-space cutoff derived from `ewald_accuracy`. The list is written under `nbmat_coulomb`/`shifts_coulomb` and aliased to `nbmat_lr`/`shifts_lr`.

## Device Handling

### Automatic Selection

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

### Placement

| Component          | Device                     |
| ------------------ | -------------------------- |
| Model              | `self.device`              |
| External LRCoulomb | `self.device`              |
| External DFTD3     | `self.device`              |
| Input tensors      | Converted to `self.device` |
| Output tensors     | Remain on `self.device`    |

## External LR Module Configuration

### LRCoulomb Setup

When `needs_coulomb=True`:

```python
LRCoulomb(
    key_in="charges",
    key_out="energy",
    method="simple",  # Default, changeable via set_lrcoulomb_method()
    rc=4.6 if metadata.get("coulomb_sr_rc") is None else metadata["coulomb_sr_rc"],
    envelope="exp" if metadata.get("coulomb_sr_envelope") is None else metadata["coulomb_sr_envelope"],
    subtract_sr=not sr_embedded,  # Based on coulomb_mode
)
```

### DFTD3 Setup

When `needs_dispersion=True` and `d3_params` available:

```python
DFTD3(
    s8=d3_params["s8"],
    a1=d3_params["a1"],
    a2=d3_params["a2"],
    s6=d3_params.get("s6", 1.0),
)
```

### How LR Modules Are Attached

External LR modules are attached based on model metadata unless overridden by constructor flags:

- If `needs_coulomb=True`, an external `LRCoulomb` is created. If `coulomb_mode="sr_embedded"`, the model already subtracts SR Coulomb internally and the external module adds full Coulomb on top.
- If `needs_dispersion=True` and `d3_params` are present, an external `DFTD3` is created. If `d3_params` are missing, initialization raises `ValueError`.

Explicit `needs_coulomb` / `needs_dispersion` flags override metadata after structural validation. An explicit `False` disables the corresponding external module; effective runtime validation still rejects incompatible enabled components.

### Cutoff Handling for LR Modules

- **Coulomb**: `set_lrcoulomb_method()` selects the method and updates the Coulomb cutoff (`inf` for `"simple"`, finite for `"dsf"`, `None` for `"ewald"`/`"pme"`).
- **DFTD3**: `set_dftd3_cutoff()` updates the DFTD3 cutoff and smoothing window.
- **Unified control**: `set_lr_cutoff()` sets both Coulomb and DFTD3 cutoffs to the same value, and keeps the DFTD3 smoothing fraction.
- **Ewald/PME**: Use per-call real-space neighbor lists estimated from `ewald_accuracy`; calculator cutoffs do not apply.

## Default Values

### LR Module Defaults

| Parameter | Default | Description |
| --- | --- | --- |
| `set_lrcoulomb_method(..., cutoff=15.0)` | `15.0` | Default LR cutoff for DSF (Å) |
| `set_lrcoulomb_method(..., ewald_accuracy=1e-6)` | `1e-6` | Default accuracy for Ewald and PME |
| `set_dftd3_cutoff(..., smoothing_fraction=0.2)` | `0.2` | DFTD3 smoothing width as fraction of cutoff |

### Coulomb Defaults

| Parameter             | Default | Description                               |
| --------------------- | ------- | ----------------------------------------- |
| `coulomb_sr_rc`       | `4.6` Å | Short-range Coulomb cutoff                |
| `coulomb_sr_envelope` | `"exp"` | Envelope function (`"exp"` or `"cosine"`) |

#### SR Coulomb Cutoff Constraint

**`coulomb_sr_rc` must be ≤ model `cutoff`**

The short-range Coulomb cutoff defines the distance within which SR Coulomb interactions are computed by the embedded `SRCoulomb` module. This cutoff must be less than or equal to the model's short-range cutoff because:

- SRCoulomb uses the same neighbor list as the neural network
- Atom pairs beyond the model cutoff are not visible to SRCoulomb
- Typical configuration: `coulomb_sr_rc=4.6` Å with model `cutoff=5.0` Å

The envelope function (`"exp"` or `"cosine"`) determines how the SR interaction smoothly decays to zero at the cutoff boundary.

## Legacy Model Compatibility

Legacy JIT models (`.jpt`) have different behavior:

Their synthesized runtime metadata remains format version 1 and records `has_embedded_lr=True`, `coulomb_mode="full_embedded"`, and no external long-range modules by default. This preserves legacy LR neighbor handling while preventing an additional external Coulomb module from being attached.

| Feature | Legacy | New Format |
| --- | --- | --- |
| Coulomb | Embedded in model | External module |
| DFTD3/D3BJ | Embedded in model | External module |
| `set_lrcoulomb_method()` | Warning, no effect | Updates method |
| `set_lr_cutoff()` | Changes the neighbor lists only; warns if an embedded DSF Coulomb or DFTD3 module has a larger cutoff. Embedded `"simple"` Coulomb and D3TS are cut at the new cutoff without a warning | Updates the neighbor lists, the DSF radius, and the DFTD3 smoothing window |
| `set_dftd3_cutoff()` | No effect on embedded modules | Updates smoothing for external DFTD3 |
| `has_external_coulomb` | `False` | `True` (if applicable) |

## Error Handling

### Common Errors

| Condition | Error |
| --- | --- |
| Invalid model type | `TypeError` |
| Missing required input key | `KeyError` |
| `hessian_vector_product` with more than one structure (`B > 1` or a multi-system `mol_idx`) | `NotImplementedError` (`eval(..., hessian=True)` accepts both and evaluates each structure in turn) |
| PME with nvalchemi-toolkit-ops < 0.4.1 | `RuntimeError` |
| Negative, unsorted, or wrong-length `mol_idx` (without a caller-supplied `nbmat`) | `ValueError` |
| NaN or infinite coordinates of a real atom, or a NaN or infinite `cell` | `ValueError` (a replayed CUDA graph returns NaN for the structure instead) |
| Flat `nbmat` with a zero-number atom before the final row, or without a final dummy row | `ValueError` |
| `charge`, `mult`, `cell`, or `pbc` with neither one entry nor one per system | `ValueError` |
| Invalid Coulomb method | `ValueError` |
| `needs_dispersion=True` without `d3_params` | `ValueError` |
| Partial or mixed PBC in mode 2 | `ValueError` on eager CPU; `RuntimeError` on CUDA or under `torch.compile` |

### Warnings

| Condition                                | Warning                  |
| ---------------------------------------- | ------------------------ |
| `set_lrcoulomb_method()` on legacy model | Warns, no effect         |
| PBC with `"simple"` Coulomb              | Auto-switches to `"dsf"` |

## Complete Example

```python
import torch
from aimnet.calculators import AIMNet2Calculator

# Create calculator
calc = AIMNet2Calculator("aimnet2")

# Check configuration
print(f"Device: {calc.device}")
print(f"Cutoff: {calc.cutoff}")
print(f"Has external Coulomb: {calc.has_external_coulomb}")
print(f"Coulomb method: {calc.coulomb_method}")

# Configure for PBC
calc.set_lrcoulomb_method("dsf", cutoff=12.0)

# Prepare input
data = {
    "coord": torch.randn(20, 3),
    "numbers": torch.randint(1, 10, (20,)),
    "charge": torch.tensor([0.0]),
}

# Run inference
result = calc.eval(data, forces=True)

print(f"Energy: {result['energy']}")
print(f"Forces shape: {result['forces'].shape}")
print(f"Charges shape: {result['charges'].shape}")
```

## Performance Tips

### Hardware Acceleration

**Use GPU for best performance:**

```python
# Automatically uses CUDA if available
calc = AIMNet2Calculator("aimnet2")
print(calc.device)  # "cuda" or "cpu"
```

GPU provides 10-50x speedup over CPU for typical workloads.

### Compile Mode

**Use `compile_model=True` for additional speedup:**

```python
# Basic compilation
calc = AIMNet2Calculator("aimnet2", compile_model=True)

# With custom compile options
calc = AIMNet2Calculator(
    "aimnet2",
    compile_model=True,
    compile_kwargs={"mode": "reduce-overhead"}
)
```

**Characteristics:**

- First call will be slow (compilation overhead)
- Subsequent calls are faster
- Works with both periodic and non-periodic systems

**When to use:**

- Long MD trajectories
- Geometry optimization with many steps
- Repeated evaluation on same system size

**When not to use:**

- Single evaluations (compilation overhead outweighs benefit)
- Varying system sizes (may trigger recompilation)

### Memory Management

**Tune `nb_threshold` for your workload:**

```python
# Conservative (less memory, earlier sparse mode)
calc = AIMNet2Calculator("aimnet2", nb_threshold=80)

# Aggressive (more memory, faster on GPU)
calc = AIMNet2Calculator("aimnet2", nb_threshold=150)
```

**For large systems on GPU:**

- Lower `nb_threshold` to use sparse mode
- Reduces memory footprint
- Enables processing larger molecules

**For many small molecules:**

- Higher `nb_threshold` to use dense mode longer
- Maximizes GPU parallelism
- Faster overall throughput

### Pre-compute Neighbor Lists

**Avoid recomputation by caching:**

```python
# First call: computes neighbor lists
result1 = calc(data, forces=True)

# If geometry unchanged, reuse same data dict
# Calculator caches neighbor lists internally
result2 = calc(data, forces=False)  # Reuses cached lists
```

**For custom workflows, provide nbmat explicitly:**

```python
# Compute once: one row per atom plus a final dummy row, unused entries = number of atoms
nbmat, _, shifts = compute_neighbor_list(coords, cutoff=5.0)

# Use many times
for _ in range(1000):
    result = calc({
        "coord": coords,
        "numbers": numbers,
        "charge": 0.0,
        "nbmat": nbmat,
        "shifts": shifts,
    }, forces=True)
```

### Coulomb Method Selection

**Choose method for your system:**

| System Type | Method | Parameter | Notes |
| --- | --- | --- | --- |
| Small non-PBC | `"simple"` | N/A | All pairs, exact |
| Large non-PBC | `"dsf"` | cutoff=12-15 Å | O(N) scaling |
| PBC systems | `"dsf"` | cutoff=12-15 Å | Fast and robust default |
| High-accuracy PBC | `"ewald"` | `ewald_accuracy=1e-6` | Reciprocal sum on k-grid |
| Large PBC cells | `"pme"` | `ewald_accuracy=1e-6` | Better asymptotic scaling than Ewald |

```python
calc.set_lrcoulomb_method("simple")

calc.set_lrcoulomb_method("dsf", cutoff=15.0)

calc.set_lrcoulomb_method("ewald")

calc.set_lrcoulomb_method("pme")
```

### Multi-threading (CPU)

**Set thread count for CPU execution:**

```python
import torch
torch.set_num_threads(4)  # Use 4 CPU cores

calc = AIMNet2Calculator("aimnet2")  # Will use CPU
```

## Frozen per-atom features

`AIMNet2Calculator.extract_features(data)` evaluates the message-passing network without energy/output heads, external Coulomb or dispersion, or long-range neighbor lists. It returns `aim` (embeddings), `charges` (the model's equilibrated partial charges), and `atom_mask`. Spin-polarized models such as AIMNet2-NSE also return `spin_charges`, the alpha minus beta spin density per atom, which sums to the number of unpaired electrons; like `eval`, they need `mult` in the input. Coordinates use Angstrom and charges use elementary-charge units. Embeddings have no physical units. Outputs are on the calculator's device in the model's floating-point dtype and carry no autograd graph. Species and charge validation match `eval`, including `validate_species=False`.

```python
features = calc.extract_features(data)
embeddings = features["aim"]
charges = features["charges"]
real_atoms = features["atom_mask"]
```

Floating-point results can differ slightly between batched and individual calls; use dtype-appropriate numerical tolerances rather than bitwise equality.

The atom axes match the input: `(N, D)` embeddings and `(N,)` charges for one structure or a flat `mol_idx` batch; `(B, N, D)` and `(B, N)` for rectangular batches. Internal padding is removed. Caller-supplied padding stays in place, marked false in `atom_mask`, with zero outputs. A padded batch that the calculator would flatten (on CPU, above `nb_threshold`, or with a cell) is packed to its real atoms before sparse neighbor construction, so dummy atoms do not affect charge equilibration; a dense batch masks them directly. Explicit mode-2 matrices retain their validated layout, and a system made only of dummy rows returns zeros. An explicit mode-1 matrix needs flat coordinates, and every atom before its final dummy row must be real: pass the real atoms only, or end them with one zero dummy atom. Other layouts raise `ValueError`.

Periodic inputs follow `eval`: the cell (one shared `(3, 3)` or `(1, 3, 3)` cell, or one per system) sets the short-range neighbors and their image shifts. No long-range Coulomb method is evaluated, so `set_lrcoulomb_method` does not change the features.

This is eager, no-gradient inference; it does not use compilation or CUDA graph replay, even on calculators created with `compile_model=True` or `cuda_graph=True`. Training calculators and legacy TorchScript models are rejected, as are models with an output head that writes `aim`, `charges`, or `spin_charges`: features are taken before the heads run and would not match `eval`. Use a compatible v2 AIMNet2 artifact. The model-level `forward_features` and `forward_features_prepared` methods share the canonical message-passing computation with ordinary `forward`. They keep the model's native masks and padding and stay attached to autograd. `forward_features` returns a new dict holding the network's prepared inputs and intermediates as well as the features, and leaves its input dict unchanged. The calculator-level method is the supported interface for mapped inference.

Global charge equilibration remains part of feature computation. Skipping long-range energy evaluation does not make embeddings independent of distant atoms or total system charge. Auxiliary custom output heads are not evaluated.
