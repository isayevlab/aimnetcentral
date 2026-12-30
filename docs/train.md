# AIMNet2 training examples.

## General workflow

### Dataset preparation

The training dataset must be formatted as an HDF5 file, with groups containing molecules of uniform size. For example, the dataset below contains 25,768 molecules with 28 atoms and 19,404 molecules with 29 atoms.

```bash
$ h5ls -r dataset.h5
/028                     Group
/028/charge              Dataset {25768}
/028/charges             Dataset {25768, 28}
/028/coord               Dataset {25768, 28, 3}
/028/energy              Dataset {25768}
/028/forces              Dataset {25768, 28, 3}
/028/numbers             Dataset {25768, 28}
/029                     Group
/029/charge              Dataset {19404}
/029/charges             Dataset {19404, 29}
/029/coord               Dataset {19404, 29, 3}
/029/energy              Dataset {19404}
/029/forces              Dataset {19404, 29, 3}
/029/numbers             Dataset {19404, 29}
```

Units should be based on Angstrom, electron-volt, and electron charge.

### Training Configuration

To access available options for the training script execute the following command:

```bash
$ aimnet train --help
```

Key components for initiating training include:

- **Training Configuration:** The base configuration file `aimnet/train/default_train.yaml` can be customized using command-line options or a separate YAML configuration file, which will override or extend default values. It is crucial to, at minimum, define the `run_name` and `data.train`.

- **Model Definition:** By default, the model defined in `aimnet/models/aimnet2.yaml` is used.

- **Self-Atomic Energies File:** This file can be generated using the following command:

```bash
$ aimnet calc_sae dataset.h5 dataset_sae.yaml
```

### Weights & Biases (W&B) Logging

The training script integrates with Weights & Biases (W&B), a platform for experiment tracking (free for personal and academic use). To monitor training progress, either a W&B account or a local Docker-based W&B server is necessary. By default, W&B operates in offline mode.

**Setting Up W&B**

- **Online Account:**

```bash
$ wandb login
```

- **Project and Entity Configuration:** Create a configuration file (e.g., `extra_conf.yaml`) with your W&B project and entity details:

```yaml
wandb:
  init:
    mode: online
    entity: your_username
    project: your_project_name
```

Pass this configuration to the `aimnet train` command using the `--config` parameter.

### Launching Training

For optimal data loader performance, it is recommended to disable numpy multithreading:

```bash
$ export OMP_NUM_THREADS=1
```

By default, training will utilize all available GPUs in a single-node, distributed data-parallel mode. To restrict training to a specific GPU (e.g., GPU 0):

```bash
$ export CUDA_VISIBLE_DEVICES=0
```

Finally, initiate the training script with default parameters and the specified `run_name`:

```bash
$ aimnet train data.train=dataset.h5 data.sae.energy.file=dataset_sae.yaml run_name=firstrun
```

### Compiled Training

Set `trainer.compile: true` to compile the AIMNet2 energy, force, and stress computation during training. Compiled training requires CUDA and supports DDP; each process or rank owns one compiled derivative graph.

- The first batch fixes the requested properties, the neighbor mode, and the ordered input keys, ranks, dtypes, and device type. Later batches may change their batch, atom, and neighbor dimensions.
- Forces are supported in neighbor modes 0, 1, and 2. For stress inputs, see [Stress training](#stress-training).
- The original AIMNet2 module remains the sole parameter and checkpoint owner. Loss evaluation, gradient clipping, and the optimizer step stay eager: the trainer calls `loss.backward()` from eager Python, which enters the compiled AOTAutograd backward for the model and derivative graph.
- Hessian and HVP requests made through a calculator with compiled inference continue to use the original eager model.

### Model Export for Distribution

To export a trained model for distribution and use with AIMNet calculators:

```bash
$ aimnet export weights.pt model.pt --model config.yaml --sae model.sae
```

Arguments:

- `weights.pt`: Raw PyTorch weights file from training
- `model.pt`: Output model file
- `--model`: Path to model YAML configuration file
- `--sae`: Path to self-atomic energies file

The export command creates a self-contained `.pt` file with:

- Model architecture configuration
- Trained weights with SAE baked into atomic shifts
- Metadata for Coulomb and dispersion handling

**Output format:** `aimnet export` writes a v2 `.pt` artifact containing model YAML, weights, and runtime metadata. See [Model Format](model_format.md) for the artifact structure, metadata fields, suffix routing, and import policy.

For inference-time Coulomb and dispersion settings, see the [Calculator](calculator.md) guide.

### Converting Legacy JIT Models

To convert an existing `.jpt` model:

```bash
$ aimnet convert model.jpt config.yaml model_new.pt
```

See [Converting Legacy Models](model_format.md#converting-legacy-models) for the complete conversion and validation workflow.

### Publishing Registry Artifacts

Maintainers publishing a registry artifact must:

1. **Convert the model:**

   ```bash
   aimnet convert aimnet2_wb97m_d3_0.jpt aimnet/models/aimnet2_dftd3_wb97m.yaml aimnet2_wb97m_d3_0.pt
   ```

2. **Validate conversion:**

   ```bash
   python scripts/validate_conversion.py aimnet2_wb97m_d3_0.pt aimnet2_wb97m_d3_0.jpt \
       --structure tests/data/caffeine.xyz
   ```

   The validation script compares energies and forces between formats and reports any discrepancies.

3. **Publish the final artifact** to approved registry storage and record its public HTTPS download URL.

4. **Update `model_registry.yaml`:**

   ```yaml
   models:
     aimnet2-wb97m-d3_0:
       family: wb97m-d3
       file: aimnet2_wb97m_d3_0.pt
       url: <public-https-download-url>
       sha256: <sha256-of-published-bytes>
   ```

   Registry keys follow the convention `aimnet2-<family>_<member>` (dash separates `aimnet2` from the family tag, trailing `_<int>` is the ensemble member index). The `file:` field keeps the original filename so cached `.pt` downloads remain valid.

   The digest is the immutable identity of the uploaded bytes. Calculate it by streaming the final public download URL twice from fresh temporary directories, reject non-HTTPS or cross-origin redirects, and require both passes to agree. Obtain maintainer approval against the authoritative upload/source record before committing the registry change. If bytes change later, publish a new filename and registry entry rather than silently replacing the digest.

### Registry Distribution and Bundling Policy

Official AIMNet distributions do not bundle model artifacts. Registry models are downloaded on demand, and cached, bundled, or newly downloaded bytes must match the registry SHA-256 digest before a path is returned. A stale bundled artifact fails closed on a checksum mismatch; it is not replaced by a network download.

Introducing bundled model artifacts later requires a separate design and release review plus explicit maintainer approval. The approved process must preserve immutable artifact filenames, bytes, and registry digests; require each bundled artifact to match its registry digest; keep checksum failures fail-closed; and add non-vacuous release checks for the actual wheel and source-distribution contents.

## Stress training

Add `stress` to `data.y` to train on periodic stress. Requirements:

- **Labels:** full `(B, 3, 3)` tensors in eV/Å^3, ASE sign convention (σ = (1/V) ∂E/∂ε; negative under compression), e.g. `atoms.get_stress(voigt=False)`. Convert VASP output by flipping the sign and dividing kBar by 1602.1766.
- **Inputs:** store a `(3, 3)` `cell` (Å, lattice vectors as rows) with every sample and add it to `data.x`, e.g. `data.x=[coord,numbers,charge,cell]`. Systems must be periodic in all three directions; a `pbc` with a non-periodic axis is refused, because the trainer applies a full 3×3 strain and the Ewald/PME backends assume a 3D lattice.
- **Loader:** stress needs explicit periodic neighbor topology, and the built-in `SizeGroupedDataset` loader builds it. Each dense batch is packed into the mode-1 layout the calculator uses (real atoms only, one trailing dummy atom, `mol_idx`), and neighbor lists with integer `shifts` are built on CPU, inside the loader workers when `num_workers > 0`. The lists are found on coordinates wrapped into the cell, but the batch keeps the coordinates as stored, with each atom's image offset folded into the shifts, so dipole and quadrupole targets stay consistent. Energy and forces training without stress is unchanged and keeps dense batches.
- **Per-atom labels:** `coord`, `numbers`, `forces`, `charges`, `spin_charges`, and `volumes` are packed per atom; `cell`, `energy`, `stress`, `charge`, `mult`, `dipole`, `quadrupole`, `pbc`, and `virial` stay per system. Any other key whose leading dimensions match `(B, N)` could be either, so the loader stops and asks you to list your per-atom labels in `data.atom_keys`, e.g. `data.atom_keys=[hirshfeld]`.
- **Cutoffs:** read from the model. `nbmat` reaches the AEV cutoff, or the radius of a short-range Coulomb or `SRRep` term if that is larger. An `LRCoulomb` with `method: ewald` or `pme` gets `nbmat_coulomb`, sized per batch to the real-space cutoff its accuracy implies. A `D3TS` module gets `nbmat_dftd3` with a 15 Å radius, the calculator's default dispersion cutoff; `D3TS` sums every listed pair, so the trained model must be evaluated with the same list. `aimnet export` records `has_embedded_d3ts`, the calculator builds a 15 Å dispersion list for it, and you should not change that with `set_dftd3_cutoff`. A calculator built from the raw model builds the same list. An embedded tabulated `DFTD3` module gets `nbmat_dftd3` sized to its `smoothing_off` cutoff (default 15 Å) and routes through its differentiable PyTorch path so dispersion contributes its full cell gradient. The outputs key does not matter.
- **Unsupported modules:** `aimnet train` refuses models it cannot train on stress correctly: an `LRCoulomb` with `method: simple` (all-pairs Coulomb has no periodic form) or `method: dsf` (inside the model forward it contributes no geometry derivative). The default `aimnet2.yaml` uses `method: simple`; switch it to `ewald` or `pme` for stress training.
- **Custom datasets:** a dataset that supplies its own lists must yield mode-1 (flat `nbmat` with a trailing dummy atom) or mode-2 (global `(B, N, M)` `nbmat`) batches with `cell` and a `shifts` tensor aligned with every neighbor matrix, and list its `nbmat*`/`shifts*` keys in `data.x`; the loader then leaves its batches alone. `aimnet train` inspects the first training batch and stops with an explanation when these inputs are missing.
- **Weighting:** stress MSE is typically around 1e-6 (eV/Å^3)^2, so the stress loss weight must be large (order 10^2–10^4) to contribute next to energy and forces.

Stress is computed as the strain derivative of the energy divided by the cell volume, the same contract as the calculator's `stress=True`.
