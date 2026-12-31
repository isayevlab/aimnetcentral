import copy
import math
import warnings
import weakref
from collections.abc import Callable, Collection, Iterator, Mapping
from types import MappingProxyType
from typing import Any, ClassVar, Literal, NamedTuple, Self, cast

import torch
from torch import Tensor, nn

from aimnet import nbops
from aimnet.models.artifact_validation import uses_default_model_import_settings, validate_runtime_model_metadata
from aimnet.models.base import load_legacy_jit
from aimnet.models.utils import (
    embedded_lrcoulomb_modules,
    has_d3ts,
    has_embedded_tabulated_dftd3,
    has_externalizable_dftd3,
)
from aimnet.modules import DFTD3, LRCoulomb
from aimnet.modules.lr import ExternalDerivativeTerms, _require_pme_capable_nvalchemiops

from . import derivatives
from ._cuda_lock import cuda_work
from ._graph_options import (
    atom_blocks_dependency_problem,
    cuda_graph_enabled,
    cuda_graph_platform_problem,
    external_stacklevel,
)
from ._model_contract import ModelContract
from .neighbors import (  # noqa: F401  (re-exported for backwards compatibility)
    AdaptiveNeighborList,
    StaticInputCache,
    _add_padding_row,
    _packed_d3_cutoff,
    _wrap_fractional,
    maybe_pad_dim0,
    maybe_unpad_dim0,
    move_coord_to_cell,
    normalize_pbc,
    pad_dim0,
)
from .resolve import resolve_model

# Sentinel for "attribute did not exist" when snapshotting/restoring instance state.
_SENTINEL = object()


# Backwards-compatible aliases; the implementations live in derivatives.py.
_sum_optional_tensor = derivatives.sum_optional_tensor
_combine_external_terms = derivatives.combine_external_terms

# Per-atom outputs of the message-passing network that extract_features returns.
_FEATURE_KEYS = ("aim", "charges", "spin_charges")


class _PackedLayout(NamedTuple):
    """Where the real atoms of a zero-padded input sit in the caller's layout.

    ``mol_flatten`` evaluates only the real atoms of a padded input;
    ``mol_unflatten`` uses this record to put the results back.
    """

    shape: torch.Size  # the caller's ``numbers`` shape, (N,) or (B, N)
    real: Tensor  # indices of the real atoms in the flattened caller layout, ascending
    n_systems: int  # systems in the caller's input, including those made only of padding
    occupied: Tensor | None  # caller indices of the systems with real atoms; None when all have some

    @classmethod
    def without_atoms(cls, device: str | torch.device) -> Self:
        """The layout of one system without any row."""
        none = torch.empty(0, dtype=torch.long, device=device)
        return cls(torch.Size((0,)), none, 1, none)

    def expand_atoms(self, value: Tensor) -> Tensor:
        """Per-atom values in the caller's layout, zero at padding (differentiable)."""
        full = value.new_zeros((self.shape.numel(), *value.shape[1:])).index_copy(0, self.real, value)
        return full.reshape(*self.shape, *value.shape[1:])

    def expand_systems(self, value: Tensor) -> Tensor:
        """Per-system values for every caller system, zero where a system has no real atom."""
        if self.occupied is None:
            return value
        return value.new_zeros((self.n_systems, *value.shape[1:])).index_copy(0, self.occupied, value)

    def expand_hessian(self, value: Tensor) -> Tensor:
        """``(R, 3, R, 3)`` over real atoms to ``(N, 3, N, 3)``, zero rows and columns at padding."""
        n_atoms, n_real = self.shape.numel(), self.real.numel()
        rows = value.new_zeros((n_atoms, 3, n_real, 3)).index_copy(0, self.real, value)
        return rows.new_zeros((n_atoms, 3, n_atoms, 3)).index_copy(2, self.real, rows)


def _build_short_range_nbmat(calc: Any, data: dict[str, Tensor]) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    """Wrap periodic coordinates and store the short-range ``nbmat`` (and ``shifts``) in ``data``.

    This is the part of neighbor construction every model call needs.
    ``make_nbmat`` adds the long-range lists on top of it, and feature-only
    inference stops here. Returns the batched cell, ``pbc`` and batch index the
    long-range lists reuse.
    """
    assert calc._max_mol_size > 0, "Molecule size is not set"
    # Canonical row order makes the downstream summation order repeatable.
    sort_rows = getattr(calc, "_deterministic", False)
    mol_idx = data.get("mol_idx")
    cell = data.get("cell")
    if cell is not None:
        data["coord"] = move_coord_to_cell(data["coord"], cell, mol_idx, data.get("pbc"))
    N = data["coord"].shape[0]
    batch_idx = mol_idx.to(torch.int32) if mol_idx is not None else None
    # Cell and pbc in the batched form nvalchemiops expects.
    if cell is not None:
        pbc = normalize_pbc(data.get("pbc"), cell, calc.device)
        cell_batched = cell.unsqueeze(0) if cell.ndim == 2 else cell
    else:
        cell_batched = None
        pbc = None
    nbmat, _, shifts = calc._nblist(
        positions=data["coord"],
        cell=cell_batched,
        pbc=pbc,
        batch_idx=batch_idx,
        fill_value=N,
    )
    nbmat, shifts = _add_padding_row(nbmat, shifts, N, sort=sort_rows)
    data["nbmat"] = nbmat
    if cell is not None:
        assert shifts is not None
        data["shifts"] = shifts
    return cell_batched, pbc, batch_idx


class AIMNet2Calculator:
    """Generic AIMNet2 calculator.

    A helper class to load AIMNet2 models and perform inference.

    Parameters
    ----------
    model : str | nn.Module
        Model name (from registry), path to model file, or nn.Module instance.
    nb_threshold : int
        Threshold for neighbor list batching. Molecules larger than this use
        flattened processing. Default is 120.
    needs_coulomb : bool | None
        Whether to add external Coulomb module. If None (default), determined
        from model metadata. If True/False, overrides metadata.
    needs_dispersion : bool | None
        Whether to add external DFTD3 module. If None (default), determined
        from model metadata. If True/False, overrides metadata.
    device : str | None
        Device to run the model on ("cuda", "cpu", or specific like "cuda:0").
        If None (default), auto-detects CUDA availability.
    compile_model : bool
        Compile the model forward with ``torch.compile``. ``fullgraph=True``
        is always requested (on CPU and CUDA); other ``compile_kwargs`` are
        passed through, and ``fullgraph=False`` is rejected. Default is
        False.
    compile_kwargs : dict | None
        Additional keyword arguments to pass to torch.compile(). Default is None.
    cache_static : bool
        Whether to cache calculator-built neighbor matrices and explicit
        external DFTD3 terms for repeated static CUDA inputs. Default is False.
        This opt-in cache is limited to exact reuse of the same non-periodic
        2D input tensors and is bypassed for Hessian, stress, training,
        caller-supplied ``mol_idx``, caller-supplied ``nbmat``, and calls
        evaluated on blocks of atoms (``inference_kernels``).
    train : bool
        Whether to enable training mode. Default is False (inference mode).
        When False, all model parameters have requires_grad=False, which
        improves torch.compile compatibility and reduces memory usage.
        Set to True only when training the model.
    deterministic : bool
        Make repeated identical evaluations bitwise reproducible on CUDA.
        Default is False. External DFT-D3 (and DSF Coulomb) take their
        differentiable pure-torch paths instead of the atomics-based
        nvalchemiops CUDA kernels. On the packed neighbor-list layout (used
        above ``nb_threshold`` atoms, for periodic input, and for
        caller-supplied ``mol_idx`` or ``nbmat``) the calculator also sorts
        the neighbor rows it builds into a canonical order (a caller-supplied
        ``nbmat`` is used as given), the Warp convolution backward gathers
        each atom's gradient in a fixed order instead of using atomics, and
        the neighbor-list gathers, their backward, and the per-molecule sums
        use fixed-order (sorted-segment) sums instead of
        ``index_add``/``scatter_add_``. Energies and forces are then bitwise
        reproducible on both layouts without
        ``torch.use_deterministic_algorithms``. CPU always uses the packed
        layout and takes the same fixed-order sums. Not covered: Hessians
        (``hessian=True`` keeps the atomic Warp ConvSV backward), stress with a
        3D ``(B, 3, 3)`` cell (the per-atom strain and cell gathers),
        Ewald/PME Coulomb (warns once), a caller-supplied batched
        ``(B, N, M)`` ``nbmat`` (mode-2 Warp kernel), legacy TorchScript
        models, and parameter gradients with ``train=True``. The fixed-order
        sums support reverse-mode autodiff of any order and ``vmap``, but not
        forward mode (``torch.func.jvp``/``jacfwd`` raise). Reproducibility also
        requires the same batch composition and order, GPU, and software
        build; changing any of them, or switching layout, shifts results at
        the rounding level, which iterative optimizers can amplify. The
        static DFTD3 cache does not apply in this mode.
    ensemble_member : int
        Zero-based member selected from a Hugging Face ensemble.
    revision : str | None
        Hugging Face repository revision, branch, or tag.
    token : str | None
        Hugging Face access token for private repositories.
    model_import_paths : Collection[str] | None
        Python imports trusted for a direct local v2 artifact or complete
        Hugging Face repository. Each entry is an exact dotted path or a
        namespace ending in ``.*``, for example
        ``{"my_package.models.CustomModel", "my_package.layers.*"}``.
    model_import_mode : {"extend", "replace", "unsafe"}
        ``extend`` adds ``model_import_paths`` to the default trusted paths;
        ``replace`` requires a nonempty collection and uses only those paths.
        ``unsafe`` cannot be combined with paths and permits arbitrary imported
        constructors, so use it only for locally trusted artifacts. Registry
        names and aliases, registry HF fallback, raw modules, and ``.jpt``
        files accept only the default settings. No mode relaxes artifact or
        metadata validation.
    cuda_graph : bool | None
        Replay repeated CUDA evaluations as CUDA graphs
        (:mod:`aimnet.calculators.cuda_graph`): when a call with
        ``coord``/``numbers``/``charge`` (and optionally ``mult``) input
        repeats a layout (same species, charges and shape), a static-layout
        engine is captured once and then replayed, with the same outputs as
        the regular path. Dense batches (``B > 1``, at most ``nb_threshold``
        atoms per structure) may include zero-number padding atoms; other
        padded inputs and other input keys (``cell``, ``mol_idx``, ``nbmat``, input tensors
        requiring grad), Hessian and stress requests, and unsupported models
        use the regular path. Default is ``False``; pass ``True`` to opt in.
        Explicit ``None`` instead reads ``AIMNET_CUDA_GRAPH`` (enabled only
        for ``1``, ``true``, ``yes``, or ``on``). Explicit booleans override
        the environment. The graph backend is not imported on CPU or when
        disabled. Requested replay that cannot apply warns once per
        calculator and reason (CPU device, ``deterministic=True``,
        unsupported model, ``nvalchemi-toolkit-ops < 0.5.0`` or
        ``warp-lang < 1.16``, ROCm, on torch 2.10 and 2.11 a compile mode that
        records CUDA graphs itself, such as ``reduce-overhead``, or one of the
        call-level reasons above).
        With ``compile_model=True``, replayed calls run the eager model, not
        the compiled forward. :meth:`clear_cuda_graphs` releases the
        captured graphs and their memory pool.
    inference_kernels : bool
        Use first-order inference kernels on eligible CUDA calls. Default is
        ``False``. Stock closed-shell models of the released size run on
        blocks of four atoms without neighbor matrices (non-periodic, full
        Coulomb; needs ``warp-lang >= 1.16``). Other eligible calls use the
        shared AEV/ConvSV and streaming full-Coulomb kernels; the Triton
        kernels among them need compute capability >= 8.0 and an importable
        ``triton``, otherwise the equivalent PyTorch expressions run (warned
        once). No effect on compiled calls (``compile_model=True``); inside
        CUDA-graph replays they are used.

    Attributes
    ----------
    model : nn.Module
        The loaded AIMNet2 model.
    device : str
        Device the model is running on ("cuda" or "cpu").
    cutoff : float
        Short-range cutoff distance in Angstroms.
    cutoff_lr : float | None
        Long-range cutoff distance, or None if no LR modules.
    external_coulomb : LRCoulomb | None
        External Coulomb module if attached.
    external_dftd3 : DFTD3 | None
        External DFTD3 module if attached.

    Notes
    -----
    External LR module behavior:

    - For file-loaded models (str): metadata is loaded from file
    - For nn.Module: metadata is read from model.metadata attribute if available
    - Explicit flags (needs_coulomb, needs_dispersion) override metadata
    - If no metadata and no explicit flags, no external LR modules are added
    """

    keys_in: ClassVar[dict[str, torch.dtype]] = {"coord": torch.float, "numbers": torch.int, "charge": torch.float}
    keys_in_optional: ClassVar[dict[str, torch.dtype]] = {
        "mult": torch.float,
        "mol_idx": torch.int,
        "nbmat": torch.int,
        "nbmat_lr": torch.int,
        "nbmat_coulomb": torch.int,
        "nbmat_dftd3": torch.int,
        "nb_pad_mask": torch.bool,
        "nb_pad_mask_lr": torch.bool,
        "shifts": torch.float,
        "shifts_lr": torch.float,
        "shifts_coulomb": torch.float,
        "shifts_dftd3": torch.float,
        "cell": torch.float,
        "pbc": torch.bool,
        "cutoff_lr": torch.float,
        "cutoff_coulomb": torch.float,
        "cutoff_dftd3": torch.float,
    }
    keys_out: ClassVar[list[str]] = ["energy", "charges", "spin_charges", "forces", "hessian", "stress"]
    atom_feature_keys: ClassVar[list[str]] = ["coord", "numbers", "charges", "spin_charges", "forces"]
    _constructed_families: ClassVar[set[str]] = set()

    def __init__(
        self,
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
    ):
        # Device selection: use provided or auto-detect
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(torch.device(device))
        self.inference_kernels = bool(inference_kernels)
        self._inference_aev_cache = None
        self._atom_block_contract: tuple[ModelContract, tuple[Any, ...]] | None = None  # see _supports_atom_blocks
        self._atom_block_support: tuple[Any, bool] = (None, False)
        self._atom_block_buffers: tuple[Any, Any] = (None, None)  # layout, buffers of the last regular call
        self.model: nn.Module
        self.external_coulomb: LRCoulomb | None = None
        self.external_dftd3: DFTD3 | None = None
        # Default cutoffs for LR modules
        self._default_dsf_cutoff = 15.0
        self._default_dftd3_cutoff = 15.0
        self._default_dftd3_smoothing = 0.2

        # Load model and get metadata
        self.model, metadata, self.cutoff = resolve_model(
            model,
            device=self.device,
            ensemble_member=ensemble_member,
            revision=revision,
            token=token,
            model_import_paths=model_import_paths,
            model_import_mode=model_import_mode,
        )

        # Keep the original module as the sole owner of parameters and state.
        # The compiled callable references that same module; replacing
        # ``self.model`` makes checkpoints and higher derivatives operate on a
        # Dynamo wrapper instead of the AIMNet2 instance.
        self._compiled_forward: Callable[[dict[str, Tensor]], dict[str, Tensor]] | None = None
        self._compile_kwargs: dict[str, Any] | None = None  # as passed to torch.compile; None without compilation
        if compile_model:
            if isinstance(self.model, torch.jit.ScriptModule):
                raise ValueError("compile_model=True is not supported for legacy TorchScript .jpt models.")
            kwargs = {"fullgraph": True}
            kwargs.update(compile_kwargs or {})
            if kwargs.get("fullgraph") is False:
                raise ValueError(
                    "compile_kwargs['fullgraph']=False is not supported; compiled inference requires a full graph."
                )
            self._compile_kwargs = kwargs
            self._compiled_forward = cast(
                Callable[[dict[str, Tensor]], dict[str, Tensor]],
                torch.compile(self.model, **kwargs),
            )
        # Resolve final flags (explicit overrides metadata)
        final_needs_coulomb = (
            needs_coulomb
            if needs_coulomb is not None
            else (metadata.get("needs_coulomb", False) if metadata is not None else False)
        )
        final_needs_dispersion = (
            needs_dispersion
            if needs_dispersion is not None
            else (metadata.get("needs_dispersion", False) if metadata is not None else False)
        )
        if metadata is not None:
            validate_runtime_model_metadata(
                metadata,
                needs_coulomb=final_needs_coulomb,
                needs_dispersion=final_needs_dispersion,
            )

        # Set up external Coulomb if needed
        if final_needs_coulomb:
            sr_embedded = metadata.get("coulomb_mode") == "sr_embedded" if metadata is not None else False
            coulomb_sr_rc = metadata.get("coulomb_sr_rc") if metadata is not None else None
            coulomb_sr_envelope = metadata.get("coulomb_sr_envelope") if metadata is not None else None
            # For PBC, user can switch to DSF/Ewald via set_lrcoulomb_method()
            # When sr_embedded=True: model has SRCoulomb which subtracts SR, so external
            # should compute FULL (subtract_sr=False) to give: (NN - SR) + FULL = NN + LR
            # When sr_embedded=False: model has no SR embedded, so external should compute
            # LR only (subtract_sr=True) to avoid double-counting
            self.external_coulomb = LRCoulomb(
                key_in="charges",
                key_out="energy",
                method="simple",
                rc=4.6 if coulomb_sr_rc is None else coulomb_sr_rc,
                envelope="exp" if coulomb_sr_envelope is None else coulomb_sr_envelope,
                subtract_sr=not sr_embedded,
            )
            with cuda_work(getattr(self, "device", None)):
                self.external_coulomb = self.external_coulomb.to(self.device)

        # Set up external DFTD3 if needed
        if final_needs_dispersion:
            d3_params = metadata.get("d3_params") if metadata else None
            if d3_params is None:
                raise ValueError(
                    "needs_dispersion=True but d3_params not found in metadata. "
                    "Provide d3_params in model metadata or set needs_dispersion=False."
                )
            self.external_dftd3 = DFTD3(
                s8=d3_params["s8"],
                a1=d3_params["a1"],
                a2=d3_params["a2"],
                s6=d3_params.get("s6", 1.0),
            )
            with cuda_work(getattr(self, "device", None)):
                self.external_dftd3 = self.external_dftd3.to(self.device)

        # A tabulated DFT-D3 left inside the model tree reaches autograd through a
        # first-order-only Function, so second derivatives and cell gradients need
        # the differentiable torch path. Detect it once so set_grad_tensors can
        # signal DFTD3 via ``_dftd3_differentiable`` when required.
        self._embedded_tabulated_dftd3 = has_embedded_tabulated_dftd3(self.model)

        # Determine if model has long-range modules (embedded or external).
        #
        # The module tree is ground truth and metadata is a hint, NOT the other
        # way round. Treating a present metadata dict as authoritative fixed
        # only the metadata-absent half of #118: a shipped solvation artifact
        # DOES carry a metadata dict, and that dict says has_embedded_lr=False
        # and has_embedded_d3ts=False while the module tree carries
        # `outputs.d3bj` and has_externalizable_dftd3() returns True. Believing
        # it left lr=False, so no LR neighbor list was built and D3BJ.forward
        # raised KeyError on the flattened path -- i.e. every system above
        # nb_threshold (measured: 119 atoms works, 125 fails).
        #
        # A stale or wrong flag can only ever cause a missing neighbor list,
        # never a spurious one, so OR-ing is safe in the direction that matters.
        has_embedded_lr = (
            bool(metadata.get("has_embedded_lr", False)) if metadata is not None else False
        ) or self._detect_embedded_lr_modules()
        self.lr = (
            hasattr(self.model, "cutoff_lr")
            or self.external_coulomb is not None
            or self.external_dftd3 is not None
            or has_embedded_lr
        )
        embedded_coulomb_method, embedded_coulomb_cutoff, embedded_ewald_pme_accuracy = self._embedded_coulomb_config()
        has_confirmed_embedded_coulomb = bool(embedded_lrcoulomb_modules(self.model))
        self._has_embedded_simple_coulomb = self.external_coulomb is None and embedded_coulomb_method == "simple"
        self._has_embedded_dsf_coulomb = (
            self.external_coulomb is None and has_confirmed_embedded_coulomb and embedded_coulomb_method == "dsf"
        )
        self._embedded_ewald_pme_accuracy = embedded_ewald_pme_accuracy if self.external_coulomb is None else None
        embedded_disp_cutoff = self._embedded_dispersion_cutoff()
        # Set cutoff_lr based on model attribute or external modules
        if hasattr(self.model, "cutoff_lr"):
            self.cutoff_lr = getattr(self.model, "cutoff_lr", float("inf"))
        elif self.external_coulomb is not None:
            # For "simple" method, use inf (all pairs). For DSF, use dsf_cutoff.
            if self.external_coulomb.method == "simple":
                self.cutoff_lr = float("inf")
            else:
                self.cutoff_lr = self._default_dsf_cutoff
        elif embedded_coulomb_method in ("ewald", "pme"):
            self.cutoff_lr = max(self._default_dsf_cutoff, embedded_disp_cutoff)
        elif embedded_coulomb_cutoff is not None:
            if math.isfinite(embedded_coulomb_cutoff) and (
                self.external_dftd3 is not None or self._has_embedded_dispersion()
            ):
                self.cutoff_lr = max(embedded_coulomb_cutoff, embedded_disp_cutoff)
            else:
                self.cutoff_lr = embedded_coulomb_cutoff
        elif self.external_dftd3 is not None or self._has_embedded_dispersion():
            self.cutoff_lr = embedded_disp_cutoff
        elif has_embedded_lr:
            # Embedded Coulomb and unknown legacy LR modules need all pairs;
            # do not silently apply the finite D3 cutoff.
            self.cutoff_lr = float("inf")
        else:
            self.cutoff_lr = None
        self.nb_threshold = nb_threshold
        self.cache_static = bool(cache_static)
        self._static_cache = StaticInputCache()
        # Identity of the last species-validated `numbers` tensor, so repeated
        # evals on the same buffer (MD/optimization loops) skip the per-step
        # D2H tolist() + set-diff in _validate_species_and_charge.
        self._species_validation_cache: tuple[tuple[Any, ...], Any, Any] | None = None
        # Last CUDA numbers tensor (identity + version), weakref and nbmat row
        # count that passed the mode-1 dummy-row check.
        self._mode1_rows_cache: tuple[tuple[Any, ...], Any, int] | None = None

        # Create adaptive neighbor list instances
        self._nblist = AdaptiveNeighborList(cutoff=self.cutoff)

        # Track separate cutoffs for LR modules
        self._coulomb_cutoff: float | None = None
        self._dftd3_cutoff: float = embedded_disp_cutoff
        if self.external_coulomb is not None:
            if self.external_coulomb.method == "simple":
                self._coulomb_cutoff = float("inf")
            elif self.external_coulomb.method in ("ewald", "pme"):
                self._coulomb_cutoff = None  # Ewald/PME manage their own cutoff
            else:
                self._coulomb_cutoff = self.external_coulomb.dsf_rc
        elif embedded_coulomb_cutoff is not None:
            self._coulomb_cutoff = embedded_coulomb_cutoff
        if self.external_dftd3 is not None:
            self._dftd3_cutoff = self.external_dftd3.smoothing_off

        # Create long-range neighbor list(s) if LR modules present
        self._nblist_lr: AdaptiveNeighborList | None = None
        self._nblist_dftd3: AdaptiveNeighborList | None = None
        self._nblist_coulomb: AdaptiveNeighborList | None = None
        self._lr_nblist_is_all_pairs: bool = False
        self._update_lr_nblists()

        # indicator if input was flattened
        self._batch: int | None = None
        # caller layout of a zero-padded input that was packed to its real atoms
        self._packed_layout: _PackedLayout | None = None
        self._max_mol_size: int = 0
        self._static_input_cache_key: tuple[Any, ...] | None = None
        self._static_input_cache_refs: tuple[Any, Any] | None = None
        # placeholder for tensors that require grad
        self._saved_for_grad: dict[str, Tensor] = {}
        # set flag of current Coulomb method
        self._coulomb_method: str | None = None
        if self.external_coulomb is not None:
            self._coulomb_method = self.external_coulomb.method
        elif embedded_coulomb_method is not None:
            self._coulomb_method = embedded_coulomb_method
        # Bookkeeping for the per-evaluation simple->dsf PBC auto-switch:
        # prepare_input stores the pre-switch Coulomb state here and eval()
        # restores it in its finally block.
        self._pbc_coulomb_restore: dict[str, Any] | None = None
        # Memoized DSF-side state from the auto-switch (incl. warmed-up adaptive
        # neighbor lists) so repeated periodic evals don't rebuild it every step.
        self._auto_dsf_state: dict[str, Any] | None = None
        # One-shot flag for the ignored-multiplicity warning (eval fires inside MD loops).
        self._mult_ignored_checked = False

        # Set training mode (default False for inference)
        self._train = train
        # Deterministic LR mode: route external D3 (and DSF Coulomb) through
        # their differentiable pure-torch paths, whose reductions are run-to-run
        # deterministic, instead of the atomics-based nvalchemiops kernels.
        self._deterministic = bool(deterministic)
        self._warned_deterministic_lr = False
        self.model.train(train)
        if not train:
            # Disable gradients on all parameters for inference mode
            for param in self.model.parameters():
                param.requires_grad_(False)
            if self.external_coulomb is not None:
                for param in self.external_coulomb.parameters():
                    param.requires_grad_(False)
            if self.external_dftd3 is not None:
                for param in self.external_dftd3.parameters():
                    param.requires_grad_(False)

        self._maybe_warn_family_mix((metadata or {}).get("family") if metadata else None)

        # Resolve opt-in before loading the backend, including on CPU-only installs.
        self._cuda_graph = None
        self._cuda_graph_warned: set[str] = set()
        on_cuda = torch.device(self.device).type == "cuda"
        if self.inference_kernels and on_cuda:
            from aimnet.kernels.triton_support import triton_unsupported_reason

            problem = atom_blocks_dependency_problem()
            if problem is not None:
                warnings.warn(
                    f"inference_kernels=True: the kernels on blocks of atoms are not used ({problem}); "
                    "the other inference kernels run instead.",
                    UserWarning,
                    stacklevel=2,
                )
            reason = triton_unsupported_reason(self.device)
            if reason is not None:
                warnings.warn(
                    f"inference_kernels=True: the Triton inference kernels are not used ({reason}); "
                    "calls that are not evaluated on blocks of atoms run the equivalent PyTorch expressions instead.",
                    UserWarning,
                    stacklevel=2,
                )
        if compile_model and self.inference_kernels and on_cuda:
            warnings.warn(
                "inference_kernels=True has no effect on compiled calls (compile_model=True): the compiled forward "
                "keeps the stock primitives. The kernels are used only by CUDA-graph replays (cuda_graph=True).",
                UserWarning,
                stacklevel=2,
            )
        if cuda_graph_enabled(cuda_graph):
            if not on_cuda:
                self._warn_cuda_graph_fallback(f"the calculator runs on {self.device}, not CUDA")
            else:
                from .cuda_graph import CUDAGraphCache

                self._cuda_graph = CUDAGraphCache.create(self, cuda_graph=True)
                if compile_model and self._cuda_graph is not None:
                    warnings.warn(
                        "compile_model=True with cuda_graph=True: calls replayed as CUDA graphs run the eager model, "
                        "not the compiled forward; only calls that fall back to the regular path use the compiled "
                        "forward. Pass cuda_graph=False to benchmark torch.compile alone.",
                        UserWarning,
                        stacklevel=2,
                    )

    def _warn_cuda_graph_fallback(self, reason: str) -> None:
        """Warn once per calculator and reason that requested CUDA-graph replay is not used.

        Mirrors ``_warned_deterministic_lr``: a flag on the instance, so long MD/optimization loops warn once.
        """
        warned = self.__dict__.setdefault("_cuda_graph_warned", set())
        if reason in warned:
            return
        warned.add(reason)
        warnings.warn(
            f"AIMNet2Calculator: CUDA-graph replay is not used ({reason}); the regular code path runs instead.",
            UserWarning,
            stacklevel=external_stacklevel(),
        )

    def clear_cuda_graphs(self) -> None:
        """Release every captured CUDA graph and its memory pool.

        Waits for running replays, drops the cached engines, and returns the graph memory pool to the device
        with ``torch.cuda.empty_cache()``, which synchronizes the device and also releases other unused cached
        blocks of this process. Outputs
        returned earlier are copies and stay valid. Later repeated calls are captured again. Also required after
        deliberate ``.data``/raw-storage mutation of model parameters. A no-op when graphs are not enabled.
        """
        graphs = getattr(self, "_cuda_graph", None)
        if graphs is not None:
            graphs.clear()

    @classmethod
    def from_legacy_jit(
        cls,
        path: str,
        *,
        device: str | None = None,
        **calculator_kwargs: Any,
    ) -> Self:
        """Construct a calculator from a trusted legacy TorchScript model.

        ``path`` must point to a trusted ``.jpt`` source. Additional keyword
        arguments are forwarded to :class:`AIMNet2Calculator`; ``model`` is
        rejected because the model is supplied by ``path``.
        """
        if "model" in calculator_kwargs:
            raise TypeError("from_legacy_jit() does not accept a model keyword argument.")
        if not uses_default_model_import_settings(
            calculator_kwargs.get("model_import_paths"),
            calculator_kwargs.get("model_import_mode", "extend"),
        ):
            raise ValueError("Import settings are not supported for .jpt sources.")
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        resolved_device = str(torch.device(resolved_device))
        loaded_model, _ = load_legacy_jit(path, resolved_device)
        return cls(model=loaded_model, device=resolved_device, **calculator_kwargs)

    def __call__(self, *args, **kwargs) -> dict[str, Any]:
        return self.eval(*args, **kwargs)

    @property
    def metadata(self) -> Mapping[str, Any] | None:
        """Read-only view of the model's metadata dict.

        Returns a read-only mapping for v2 .pt models, or ``None`` for raw
        ``nn.Module`` inputs that don't carry metadata. Downstream consumers
        should prefer this accessor over reaching into the private
        ``model._metadata`` attribute.
        """
        metadata = getattr(self.model, "_metadata", None)
        return MappingProxyType(metadata) if metadata is not None else None

    @property
    def implemented_species(self) -> tuple[int, ...] | None:
        """Atomic numbers the model supports, ascending, or None if its metadata does not list them."""
        species = (self.metadata or {}).get("implemented_species")
        return tuple(sorted({int(number) for number in species})) if species else None

    def _maybe_warn_family_mix(self, family: str | None) -> None:
        """If multiple distinct families have been constructed in this process,
        emit a one-time UserWarning about energy-scale incompatibility.

        ``family=None`` is the no-op contract — calculators built from raw
        ``nn.Module`` inputs or from .pt files that don't declare ``family``
        in metadata pass ``None`` here and skip both tracking and warning.

        Use Python's standard warnings filters if this warning needs to be silenced.
        """
        if family is None:
            return
        already_warned = family in self._constructed_families
        self._constructed_families.add(family)
        if not already_warned and len(self._constructed_families) > 1:
            warnings.warn(
                f"AIMNet2Calculator instances from different families have been "
                f"constructed in this process: {sorted(self._constructed_families)}. "
                f"Energy targets and reference conventions differ across families "
                f"(e.g. rxn uses a learned shifted-electronic scale, while wb97m-d3 "
                f"and b973c-d3 use different DFT targets). Do not mix or compare "
                f"energies across families.",
                UserWarning,
                stacklevel=2,
            )

    def _maybe_warn_mult_ignored(self, data: dict[str, Any]) -> None:
        """Warn once per instance if ``mult`` != 1 is passed to a closed-shell model.

        ``num_charge_channels=1`` models (e.g. the default aimnet2/wb97m-d3)
        never read ``mult``, while the ASE/pysisyphus/torch-sim wrappers pass it
        unconditionally — without this warning a user requesting an open-shell
        state would silently get the closed-shell result. NSE models
        (num_charge_channels=2) consume ``mult`` and skip the check.

        Use Python's standard warnings filters if this warning needs to be silenced.
        """
        if self._mult_ignored_checked or self.is_nse:
            return
        mult = data.get("mult")
        if mult is None:
            return
        if isinstance(mult, Tensor) and mult.device.type != "cpu":
            # Inspecting a GPU tensor forces a D2H sync; do it at most once per
            # calculator instance (mult is invariant within MD/optimization loops).
            self._mult_ignored_checked = True
            mult_t = mult.detach()
        else:
            mult_t = torch.as_tensor(mult)
        if bool((mult_t != 1).any()):
            self._mult_ignored_checked = True
            warnings.warn(
                f"Input mult={mult_t.flatten().tolist()} is ignored: this model is "
                f"closed-shell (num_charge_channels=1) and does not use spin "
                f"multiplicity, so the result corresponds to the closed-shell state. "
                f"For radicals/open-shell systems use an NSE model, e.g. "
                f"`isayevlab/aimnet2-nse`.",
                UserWarning,
                stacklevel=2,
            )

    @property
    def has_external_coulomb(self) -> bool:
        """Check if calculator has external Coulomb module attached.

        Returns True for new-format models that were trained with Coulomb
        and have it externalized. For legacy models, Coulomb is embedded
        in the model itself, so this returns False.
        """
        return self.external_coulomb is not None

    @property
    def has_external_dftd3(self) -> bool:
        """Check if calculator has external DFTD3 module attached.

        Returns True for new-format models that were trained with DFTD3/D3BJ
        dispersion and have it externalized. For legacy models or D3TS models,
        dispersion is embedded in the model itself, so this returns False.
        """
        return self.external_dftd3 is not None

    @property
    def is_nse(self) -> bool:
        """Return True if the model supports spin-polarized charges (NSE, num_charge_channels=2)."""
        return getattr(self.model, "num_charge_channels", 1) == 2

    @property
    def coulomb_method(self) -> str | None:
        """Get the current Coulomb method.

        Returns
        -------
        str | None
            One of "simple", "dsf", "ewald", "pme", or None if no external
            Coulomb. For legacy models with embedded Coulomb, returns None.
        """
        if self.external_coulomb is not None:
            return self.external_coulomb.method
        return None

    @property
    def coulomb_cutoff(self) -> float | None:
        """Get the current Coulomb cutoff distance.

        Returns
        -------
        float | None
            The cutoff distance for Coulomb calculations, or None if not
            applicable. For ``"simple"`` this is ``inf``; for ``"ewald"`` and
            ``"pme"`` this is ``None`` (cutoff is estimated per call from
            ``ewald_accuracy``). Use ``set_lrcoulomb_method()`` to change.
        """
        return self._coulomb_cutoff

    @property
    def dftd3_cutoff(self) -> float:
        """Get the current DFTD3 cutoff distance.

        Returns
        -------
        float
            The cutoff distance for DFTD3 calculations in Angstroms.
        """
        return self._dftd3_cutoff

    def _detect_embedded_lr_modules(self) -> bool:
        """Detect embedded long-range modules from the module tree.

        Fallback for pre-metadata artifacts: a model carrying an LRCoulomb,
        D3TS, or DFTD3/D3BJ submodule needs a long-range neighbor list even
        though no metadata flag says so.
        """
        model = self.model
        return (
            bool(embedded_lrcoulomb_modules(model))
            or has_d3ts(model)
            or has_externalizable_dftd3(model)
            or has_embedded_tabulated_dftd3(model)
            or any(getattr(m, "original_name", None) == "DFTD3" for m in model.modules())
        )

    def _has_embedded_dispersion(self) -> bool:
        """Check if model has embedded dispersion (not externalized).

        Reads `has_embedded_d3ts` from metadata when present (the authoritative
        source for new conversions). Falls back to heuristics for legacy .pt
        files that don't carry the explicit flag. Returns False when no metadata
        is available.

        Returns
        -------
        bool
            True if model has embedded dispersion module (D3TS or legacy DFTD3).
        """
        # Module tree first, and unconditionally: a model that CARRIES a
        # dispersion module needs a finite D3 cutoff whatever its metadata
        # says. A shipped solvation artifact declares has_embedded_d3ts=False while
        # holding `outputs.d3bj`; believing the flag left cutoff_lr at inf, and
        # the naive neighbor list then tried to allocate a [125, 8.4e17] matrix
        # ("Storage size calculation overflowed") on the flattened path.
        if (
            has_d3ts(self.model)
            or has_externalizable_dftd3(self.model)
            or has_embedded_tabulated_dftd3(self.model)
            or any(getattr(m, "original_name", None) == "DFTD3" for m in self.model.modules())
        ):
            return True

        meta = self.metadata
        if meta is None:
            return False

        # Authoritative path (new conversions): explicit D3TS flag.
        if "has_embedded_d3ts" in meta:
            return bool(meta["has_embedded_d3ts"])

        # Legacy format: embedded D3 parameters identify dispersion without
        # conflating it with the independent has_embedded_lr transport flag.
        return not meta.get("needs_dispersion", False) and meta.get("d3_params") is not None

    def _has_embedded_coulomb(self) -> bool:
        """Check if model has embedded Coulomb (not externalized).

        Checks the module tree first so an ``LRCoulomb`` submodule under any
        key is always recognized, then falls back to metadata flags.

        Returns
        -------
        bool
            True if model has embedded Coulomb module.
        """
        if embedded_lrcoulomb_modules(self.model):
            return True
        meta = self.metadata
        if meta is None:
            return False
        # If needs_coulomb=False and coulomb_mode is not "none", Coulomb is embedded
        # (legacy JIT models have full Coulomb embedded)
        return not meta.get("needs_coulomb", False) and meta.get("coulomb_mode", "none") != "none"

    def _embedded_dispersion_cutoff(self) -> float:
        """Return the required finite cutoff for embedded dispersion modules (at least ``_default_dftd3_cutoff``)."""
        embedded_dftd3_cutoffs = [
            float(getattr(m, "smoothing_off", 0.0))
            for m in self.model.modules()
            if isinstance(m, DFTD3) or getattr(m, "original_name", None) == "DFTD3"
        ]
        return max([self._default_dftd3_cutoff, *embedded_dftd3_cutoffs])

    def _embedded_coulomb_config(self) -> tuple[str | None, float | None, float | None]:
        """Return ``(method, cutoff, ewald_pme_accuracy)`` for embedded Coulomb modules, if present.

        Distinguishes embedded ``LRCoulomb(method="simple")`` (all-pairs,
        ``inf`` cutoff) from ``LRCoulomb(method="dsf")`` (finite ``dsf_rc``)
        and ``LRCoulomb(method="ewald" | "pme")`` (``None`` cutoff, per-call
        real-space neighbor list sized for the strictest ``ewald_accuracy``).
        """
        mods = embedded_lrcoulomb_modules(self.model)
        if mods:
            methods = [str(getattr(m, "method", "simple")) for m in mods]
            unique_methods = set(methods)
            if len(unique_methods) > 1:
                raise ValueError(f"Mixed embedded LRCoulomb methods are not supported: {sorted(unique_methods)}")
            method = methods[0]
            if method not in ("dsf", "ewald", "pme"):
                return "simple", float("inf"), None
            if method == "dsf":
                return "dsf", max(float(getattr(m, "dsf_rc", self._default_dsf_cutoff)) for m in mods), None
            strictest_accuracy = min(float(getattr(mod, "ewald_accuracy", 1e-8)) for mod in mods)
            return method, None, strictest_accuracy
        if self._has_embedded_coulomb():
            return "simple", float("inf"), None
        return None, None, None

    def _should_use_separate_nblist(self, cutoff1: float, cutoff2: float) -> bool:
        """Check if two cutoffs differ enough to warrant separate neighbor lists.

        Parameters
        ----------
        cutoff1 : float
            First cutoff distance.
        cutoff2 : float
            Second cutoff distance.

        Returns
        -------
        bool
            True if cutoffs differ by more than 20%, False otherwise.
        """
        # Handle edge cases
        if cutoff1 <= 0 or cutoff2 <= 0:
            return False
        if not math.isfinite(cutoff1) or not math.isfinite(cutoff2):
            return False
        ratio = max(cutoff1, cutoff2) / min(cutoff1, cutoff2)
        return ratio > 1.2

    def _update_lr_nblists(self) -> None:
        """Update long-range neighbor list instances based on current cutoffs.

        Creates separate neighbor lists for DFTD3 and Coulomb if their cutoffs
        differ by more than 20%. Otherwise, uses a single shared neighbor list.
        Ewald uses its own internal neighbor list and ignores cutoffs.
        """
        self._lr_nblist_is_all_pairs = False
        if not self.lr:
            self._nblist_lr = None
            self._nblist_dftd3 = None
            self._nblist_coulomb = None
            return

        has_dftd3 = self.external_dftd3 is not None or self._has_embedded_dispersion()
        has_coulomb = self.external_coulomb is not None or self._has_embedded_coulomb()

        if not has_dftd3 and not has_coulomb:
            # self.lr is set (embedded LR via metadata or a model cutoff_lr
            # attribute) but neither dispersion nor Coulomb could be identified.
            # The constructor resolves this case to an all-pairs cutoff_lr
            # ("unknown legacy LR modules need all pairs"); mirror it here.
            # Leaving every LR list None makes any flattened (mode-1)
            # evaluation KeyError on nbmat_lr inside the embedded module.
            finite = self.cutoff_lr is not None and math.isfinite(self.cutoff_lr)
            cutoff = self.cutoff_lr if finite else 1e6
            self._lr_nblist_is_all_pairs = not finite
            self._nblist_lr = AdaptiveNeighborList(cutoff=cutoff)
            self._nblist_dftd3 = None
            self._nblist_coulomb = None
            return

        # Determine effective cutoffs (None means no neighbor list needed for that module)
        dftd3_cutoff = self._dftd3_cutoff if has_dftd3 else 0.0
        coulomb_cutoff = self._coulomb_cutoff if has_coulomb and self._coulomb_cutoff is not None else 0.0

        # Check if we need separate neighbor lists (both finite and differ by >20%).
        # When both DSF Coulomb and dispersion are embedded and dispersion has the larger
        # cutoff, keep a single shared list so legacy embedded D3TS reading `nbmat_lr`
        # does not lose pairs beyond `coulomb_cutoff`.
        if (
            has_dftd3
            and has_coulomb
            and math.isfinite(dftd3_cutoff)
            and math.isfinite(coulomb_cutoff)
            and coulomb_cutoff > 0
            and self._should_use_separate_nblist(dftd3_cutoff, coulomb_cutoff)
            and not (
                self._has_embedded_dsf_coulomb and self._has_embedded_dispersion() and dftd3_cutoff > coulomb_cutoff
            )
        ):
            # Use separate neighbor lists
            self._nblist_dftd3 = AdaptiveNeighborList(cutoff=dftd3_cutoff)
            self._nblist_coulomb = AdaptiveNeighborList(cutoff=coulomb_cutoff)
            self._nblist_lr = None
            return

        # Use single shared neighbor list with max cutoff
        max_cutoff = 0.0
        if has_dftd3 and math.isfinite(dftd3_cutoff):
            max_cutoff = max(max_cutoff, dftd3_cutoff)
        if has_coulomb:
            if coulomb_cutoff == float("inf"):
                # Simple Coulomb needs all pairs
                self._lr_nblist_is_all_pairs = True
                self._nblist_lr = AdaptiveNeighborList(cutoff=1e6)
                self._nblist_dftd3 = None
                self._nblist_coulomb = None
                return
            if math.isfinite(coulomb_cutoff) and coulomb_cutoff > 0:
                max_cutoff = max(max_cutoff, coulomb_cutoff)

        if max_cutoff > 0:
            self._nblist_lr = AdaptiveNeighborList(cutoff=max_cutoff)
        else:
            self._nblist_lr = None
        self._nblist_dftd3 = None
        self._nblist_coulomb = None

    def set_lrcoulomb_method(
        self,
        method: Literal["simple", "dsf", "ewald", "pme"],
        cutoff: float = 15.0,
        dsf_alpha: float = 0.2,
        ewald_accuracy: float = 1e-6,
    ):
        """Set the long-range Coulomb method.

        Parameters
        ----------
        method : str
            One of "simple", "dsf", "ewald", or "pme".
        cutoff : float
            Cutoff distance for DSF neighbor list. Default is 15.0.
            Silently ignored for "ewald" and "pme" (which estimate their own
            real-space cutoffs from ``ewald_accuracy``).
        dsf_alpha : float
            Alpha parameter for DSF method. Default is 0.2.
        ewald_accuracy : float
            Target accuracy for Ewald and PME summation. Controls the
            real-space and reciprocal-space cutoffs (and PME mesh dimensions).
            Smaller values give higher accuracy at the cost of more
            computation. Default is 1e-6, matching the nvalchemiops default.

            The Ewald cutoffs follow the Kolafa-Perram formula:
            - eta = (V^2 / N)^(1/6) / sqrt(2*pi)
            - cutoff_real = sqrt(-2 * ln(accuracy)) * eta
            - cutoff_recip = sqrt(-2 * ln(accuracy)) / eta

        Notes
        -----
        For new-format models with external Coulomb, this updates the external module.
        For legacy models with embedded Coulomb, a warning is issued as those modules
        cannot be modified at runtime.

        ``"ewald"`` and ``"pme"`` both require periodic systems (``cell`` set);
        invoking the calculator without a cell raises ``ValueError`` at
        ``prepare_input``.

        Hessian note: ``"dsf"``, ``"ewald"``, and ``"pme"`` Hessians are all
        computed under the same relaxed-charge contract (fully autograd,
        including the charge-response coupling ``d^2E/(dq.dr)`` through the
        model's predicted charges). Ewald and PME evaluate the same lattice
        sum and are directly comparable; DSF remains a shifted-force
        truncation of the PES, so its curvature still differs from the full
        lattice sum for pairs near the cutoff.

        ``"pme"`` requires nvalchemi-toolkit-ops >= 0.4.1 and raises
        ``RuntimeError`` on older versions (0.4.0 silently corrupts train-mode
        PME forces).
        """
        with cuda_work(getattr(self, "device", None)):
            if method not in ("simple", "dsf", "ewald", "pme"):
                raise ValueError(f"Invalid method: {method}")
            if method == "pme":
                _require_pme_capable_nvalchemiops()

            # Warn if model has embedded Coulomb (legacy models)
            if self._has_embedded_coulomb() and self.external_coulomb is None:
                warnings.warn(
                    "Model has embedded Coulomb module (legacy format). "
                    "set_lrcoulomb_method() only affects external Coulomb modules. "
                    "For legacy models, the Coulomb method cannot be changed at runtime.",
                    stacklevel=2,
                )
                return

            # Update external LRCoulomb module if present
            if self.external_coulomb is not None:
                self.external_coulomb.method = method
                if method == "dsf":
                    self.external_coulomb.dsf_alpha = dsf_alpha
                    self.external_coulomb.dsf_rc = cutoff
                elif method in ("ewald", "pme"):
                    self.external_coulomb.ewald_accuracy = ewald_accuracy

            # Update _coulomb_cutoff based on method
            if method == "simple":
                self._coulomb_cutoff = float("inf")
            elif method == "dsf":
                self._coulomb_cutoff = cutoff
            elif method in ("ewald", "pme"):
                # Ewald/PME estimate their own real-space cutoff per call.
                self._coulomb_cutoff = None

            # Update cutoff_lr for backward compatibility
            if self._coulomb_cutoff is not None:
                self.cutoff_lr = self._coulomb_cutoff
            else:
                # Ewald/PME - use DFTD3 cutoff if available, else None
                self.cutoff_lr = self._dftd3_cutoff if self.external_dftd3 is not None else None

            self._coulomb_method = method
            # Method/cutoff changed; the memoized auto-switch DSF state is stale.
            self._auto_dsf_state = None
            self._update_lr_nblists()
            self._clear_static_nbmat_cache()

    def set_lr_cutoff(self, cutoff: float) -> None:
        """Set the unified long-range cutoff for all LR modules.

        Parameters
        ----------
        cutoff : float
            Cutoff distance in Angstroms, for the LR neighbor lists and for the
            external modules that read them. ``inf`` keeps all Coulomb pairs and
            is not allowed with DSF.

        Notes
        -----
        Has the same effect as setting the Coulomb and the DFTD3 cutoff separately:

        - With DSF, the cutoff radius of the DSF potential changes too.
        - The smoothing window of an external DFTD3 module moves to end at
          ``cutoff``. Its width stays the same fraction of the cutoff, so a
          ``smoothing_fraction`` given to ``set_dftd3_cutoff()`` is kept.
        - With ``inf``, dispersion (external or embedded in the model) keeps a
          finite cutoff: its present one, or the default of 15 if that is larger.
        - Ewald/PME use their own per-call neighbor lists and ignore this cutoff.
        - With ``"simple"``, a finite cutoff leaves out the Coulomb pairs beyond
          it only for inputs evaluated with neighbor lists. A dense
          ``(B, N, 3)`` batch on CUDA with ``N`` up to ``nb_threshold`` keeps
          all Coulomb pairs, and only its DFTD3 range changes.
        - With ``"simple"``, a periodic input is still evaluated with DSF at its
          default cutoff of 15; call ``set_lrcoulomb_method("dsf", cutoff=...)``
          to choose it.

        Modules embedded in the model cannot be changed. A warning is given if
        an embedded DSF Coulomb or DFTD3 module has a radius larger than
        ``cutoff``. Other embedded long-range terms (``"simple"`` Coulomb, D3TS)
        lose the pairs beyond ``cutoff``, wherever neighbor lists are used,
        without a warning.
        """
        with cuda_work(getattr(self, "device", None)):
            if not cutoff > 0:  # also catches NaN
                raise ValueError(f"cutoff must be positive, got {cutoff}")
            external_dsf = self.external_coulomb is not None and self._coulomb_method == "dsf"
            if external_dsf and not math.isfinite(cutoff):
                raise ValueError(
                    "DSF Coulomb needs a finite cutoff; call set_lrcoulomb_method('simple') to include all pairs."
                )
            self._warn_embedded_lr_cutoff(cutoff)

            # Update both cutoffs (but not for ewald/pme which manage their own)
            if self._coulomb_method not in ("ewald", "pme"):
                self._coulomb_cutoff = cutoff
            if external_dsf:
                assert self.external_coulomb is not None
                self.external_coulomb.dsf_rc = cutoff
            self._dftd3_cutoff = cutoff if math.isfinite(cutoff) else self._finite_dftd3_cutoff()
            if self.external_dftd3 is not None:
                d3 = self.external_dftd3
                has_window = 0 < d3.smoothing_off < math.inf
                fraction = 1 - d3.smoothing_on / d3.smoothing_off if has_window else self._default_dftd3_smoothing
                d3.set_smoothing(self._dftd3_cutoff, fraction)
            self.cutoff_lr = cutoff
            if self._coulomb_method in ("ewald", "pme") and not math.isfinite(cutoff):
                # No list has an infinite cutoff here; same value as in set_lrcoulomb_method().
                self.cutoff_lr = self._dftd3_cutoff if self.external_dftd3 is not None else None
            # Cutoffs changed; the memoized auto-switch DSF state is stale.
            self._auto_dsf_state = None
            self._update_lr_nblists()
            self._clear_static_nbmat_cache()

    def _finite_dftd3_cutoff(self) -> float:
        """Dispersion cutoff for an infinite LR cutoff: the largest finite one in use, at least the default."""
        cutoffs = [self._default_dftd3_cutoff, self._dftd3_cutoff]
        if self.external_dftd3 is not None:
            cutoffs.append(self.external_dftd3.smoothing_off)
        cutoffs += [radius for name, radius in self._embedded_lr_radii() if name == "DFTD3"]
        return max(c for c in cutoffs if math.isfinite(c))

    def _embedded_lr_radii(self) -> Iterator[tuple[str, float]]:
        """Class name and fixed radius of each DSF Coulomb and DFTD3 module inside the model."""
        for module in self.model.modules():
            # TorchScript keeps the class name of a scripted module in ``original_name``.
            name = getattr(module, "original_name", type(module).__name__)
            if name == "LRCoulomb" and getattr(module, "method", None) == "dsf":
                radius = getattr(module, "dsf_rc", None)
            elif name == "DFTD3":
                radius = getattr(module, "smoothing_off", None)
            else:
                continue
            if radius is not None:
                yield name, radius

    def _warn_embedded_lr_cutoff(self, cutoff: float) -> None:
        """Warn about modules inside the model whose own radius reaches beyond a new neighbor-list cutoff."""
        for name, radius in self._embedded_lr_radii():
            if radius > cutoff:
                warnings.warn(
                    f"The model has an embedded {name} module with a fixed cutoff of {radius:g} Angstrom. "
                    f"set_lr_cutoff({cutoff:g}) removes neighbors that this module needs, so its energy is cut off "
                    "without its shift or smoothing.",
                    stacklevel=3,
                )

    def set_dftd3_cutoff(self, cutoff: float | None = None, smoothing_fraction: float | None = None) -> None:
        """Set DFTD3 cutoff and smoothing.

        Parameters
        ----------
        cutoff : float | None
            Cutoff distance in Angstroms for DFTD3 calculation.
            Default is _default_dftd3_cutoff (15.0).
        smoothing_fraction : float | None
            Fraction of cutoff used as smoothing width.
            Default is _default_dftd3_smoothing (0.2).

        Notes
        -----
        This method only affects external DFTD3 modules attached to
        new-format models. For legacy models with embedded DFTD3,
        the smoothing is fixed.

        Updates _dftd3_cutoff and rebuilds neighbor lists.
        """
        with cuda_work(getattr(self, "device", None)):
            if cutoff is None:
                cutoff = self._default_dftd3_cutoff
            if smoothing_fraction is None:
                smoothing_fraction = self._default_dftd3_smoothing

            self._dftd3_cutoff = cutoff
            if self.external_dftd3 is not None:
                self.external_dftd3.set_smoothing(cutoff, smoothing_fraction)
            # Cutoffs changed; the memoized auto-switch DSF state is stale.
            self._auto_dsf_state = None
            self._update_lr_nblists()
            self._clear_static_nbmat_cache()

    def _validate_species_and_charge(self, data: dict[str, Any]) -> None:
        """Validate input elements and net charge against model metadata.

        Raises ``ValueError`` for atomic numbers outside the model's
        ``implemented_species`` or for net-charged systems when the model
        declares ``supports_charged_systems == False``. Silent no-op for models
        that did not declare ``implemented_species`` (older ``.pt``, raw
        ``nn.Module``). Shared by :meth:`eval` and
        :meth:`hessian_vector_product` so both enforce the same contract.

        The species part costs a D2H tolist() per call, so it is skipped when
        the same ``numbers`` tensor was already validated (identity + ``_version``
        cache); the charge part inspects per-call values and always runs.
        """
        if "numbers" not in data:
            # Guarded so prepare_input still owns the missing-key error path with
            # its descriptive "Missing key numbers" message.
            return
        impl = (self.metadata or {}).get("implemented_species") or []
        if impl:
            numbers = data["numbers"]
            cache_key = self._numbers_validation_key(numbers)
            cached = self._species_validation_cache
            cache_hit = (
                cache_key is not None
                and cached is not None
                and cached[0] == cache_key
                and cached[1]() is numbers
                and cached[2] is impl
            )
            if not cache_hit:
                self._validate_numbers(numbers, impl)
                if cache_key is not None:
                    # The weakref guards a recycled id()/data_ptr() at the same
                    # address; _version in the key guards in-place mutation of a
                    # kept-alive buffer. impl is compared by identity to catch
                    # metadata swaps between calls.
                    self._species_validation_cache = (cache_key, weakref.ref(numbers), impl)
        meta = self.metadata or {}
        if meta.get("supports_charged_systems") is False:
            # torch.as_tensor handles scalars, lists, ndarrays, 0-d and N-d tensors
            # uniformly so per-system charges in batched inputs (e.g. batched-NEB)
            # don't raise the misleading "only one element tensors..." from float().
            charge_t = torch.as_tensor(data.get("charge", 0.0))
            if charge_t.numel() > 0 and float(charge_t.abs().max().item()) > 1e-6:
                bad = charge_t[charge_t.abs() > 1e-6].flatten().tolist()
                raise ValueError(
                    f"This model does not support net-charged systems "
                    f"(got non-zero charge(s) {bad}). Net-neutral zwitterions are supported. "
                    f"For ions use `isayevlab/aimnet2-wb97m-d3`. "
                    f"Pass validate_species=False to bypass."
                )

    def _validate_numbers(self, numbers: Any, impl: Any) -> None:
        """Raise for atomic numbers outside ``implemented_species`` (costs a D2H sync)."""
        # numbers may be a raw list, ndarray, or tensor — normalize first.
        seen = {int(z) for z in torch.as_tensor(numbers).flatten().tolist() if int(z) > 0}
        unsupported = sorted(seen - set(impl))
        if unsupported:
            raise ValueError(
                f"Atomic numbers {unsupported} are not in this model's "
                f"implemented_species {sorted(impl)}. This model was trained on "
                f"a restricted element set; passing other elements yields undefined "
                f"output. For broader element coverage on equilibrium structures use "
                f"`isayevlab/aimnet2-wb97m-d3`; for radicals/open-shell systems use "
                f"`isayevlab/aimnet2-nse`. Pass validate_species=False to bypass."
            )

    @staticmethod
    def _numbers_validation_key(value: Any) -> tuple[Any, ...] | None:
        """Identity key for skipping repeated species validation of one tensor.

        Unlike :meth:`_tensor_identity_key` (CUDA-only, static nbmat cache),
        this accepts any dense tensor — CPU inputs also pay the per-step
        tolist() + set-diff otherwise. ``_version`` in the key guards in-place
        mutation of a reused buffer.
        """
        if not isinstance(value, Tensor) or value.is_sparse:
            return None
        try:
            version = int(value._version)
        except RuntimeError:
            return None
        return (
            id(value),
            str(value.device),
            str(value.dtype),
            tuple(int(dim) for dim in value.shape),
            tuple(int(stride) for stride in value.stride()),
            int(value.data_ptr()),
            int(value.storage_offset()),
            version,
        )

    def _validate_finite(self, data: dict[str, Any]) -> None:
        """Raise ``ValueError`` for NaN or infinite coordinates or cell, which the model does not pass on.

        Distances to a non-finite atom fail every cutoff comparison, so the
        atom drops out of the neighbor lists and the energy and forces come
        out finite and wrong. The values are read in the model's precision on
        the device the caller keeps them on. A finite sum proves that every
        term is finite, so all-finite input costs one reduction and one host
        read. Otherwise a second reduction leaves out the padding, on the same
        device, and only an error (or ``numbers`` on another device) copies the
        input to the host.
        """
        if data.get("coord") is None:
            return  # to_input_tensors reports the missing key
        coord = torch.as_tensor(data["coord"], dtype=self.keys_in["coord"]).detach()
        cell = data.get("cell")
        total = coord.sum()
        if cell is not None:
            cell = torch.as_tensor(cell, dtype=self.keys_in_optional["cell"]).detach()
            total = total + cell.sum().to(total.device)
        if math.isfinite(total.item()):
            return
        numbers = None if data.get("numbers") is None else torch.as_tensor(data["numbers"])
        if numbers is not None and numbers.device == coord.device and numbers.shape == coord.shape[:-1]:
            # x - x is zero for every finite x, so this sum cannot overflow.
            total = torch.where((numbers != 0).unsqueeze(-1), coord - coord, 0.0).sum()
            if cell is not None:
                total = total + (cell - cell).sum().to(total.device)
            if math.isfinite(total.item()):
                return
        self._reject_nonfinite(data, coord.cpu(), None if cell is None else cell.cpu())

    @staticmethod
    def _reject_nonfinite(data: dict[str, Any], coord: Tensor, cell: Tensor | None) -> None:
        """Raise if a non-finite value belongs to a real atom or to the cell of a system that has one.

        Zero-number padding may have any coordinates, and a system made only
        of padding any cell.
        """
        real = torch.ones(coord.shape[:-1], dtype=torch.bool)
        if data.get("numbers") is not None:
            numbers = torch.as_tensor(data["numbers"]).cpu()
            if numbers.shape == real.shape:
                real = numbers != 0
        bad = (real & ~torch.isfinite(coord).all(dim=-1)).nonzero().squeeze(-1).tolist()
        if bad:
            more = f" and {len(bad) - 5} more" if len(bad) > 5 else ""
            raise ValueError(f"Coordinates must be finite; got NaN or infinity for atoms {bad[:5]}{more}")
        if cell is None:
            return
        bad_cells = (~torch.isfinite(cell)).flatten(-2).any(dim=-1)
        if bad_cells.numel() > 1:  # one cell per system
            mol_idx = data.get("mol_idx")
            if real.ndim == 2:
                systems = real.nonzero()[:, 0]
            elif mol_idx is not None and len(mol_idx) == len(real):
                systems = torch.as_tensor(mol_idx).cpu()[real]
            else:
                systems = torch.arange(bad_cells.numel())
            hit = torch.isin(bad_cells.nonzero(), systems).any()
        else:
            hit = bad_cells.any() and real.any()
        if hit:
            raise ValueError("The cell must be finite; got NaN or infinity")

    def eval(
        self, data: dict[str, Any], forces=False, stress=False, hessian=False, *, validate_species: bool = True
    ) -> dict[str, Any]:
        """Run the model on ``data`` and return the output dict.

        For a single structure each value is a ``Tensor``. For batched Hessian
        requests the output is collected per structure: a 3D ``coord`` batch
        (B, N, 3) yields values with a new leading batch dim (stacked), while a
        multi-molecule ``mol_idx`` input yields a per-molecule ``list[Tensor]``
        for each key (molecules are independent and generally ragged). Each
        structure is evaluated with its own ``charge``, ``mult``, ``cell`` and
        ``pbc``; a single value, ``(3, 3)`` or ``(1, 3, 3)`` cell, or ``(3,)``
        ``pbc`` applies to every structure.

        Atoms with ``numbers == 0`` are padding. They may sit anywhere in a
        structure, with any coordinates, and never affect the real atoms.
        Every per-atom output keeps the caller's layout with zeros at padding,
        including the Hessian: ``(N, 3, N, 3)`` with zero rows and columns for
        one structure, stacked ``(B, N, 3, N, 3)`` for a padded batch. A
        structure made only of padding returns zeros, whatever its charge.
        This differs from an explicit ``(B, N, M)`` ``nbmat`` (mode 2), whose
        Hessians cover the real atoms only. A flat ``(rows, M)`` ``nbmat``
        (mode 1) reserves its final row for a dummy atom, and every earlier
        row must be a real atom; any other layout raises ``ValueError``.

        NaN or infinite coordinates of a real atom, or such a ``cell``, raise
        ``ValueError``, whatever ``validate_species`` is. The one exception is
        a call replayed as a captured CUDA graph (``cuda_graph=True``): there
        the energy, forces and charges of the affected structure are ``nan``.
        The dense graph engine makes no host read per replay, and both graph
        engines return ``nan``, so that a replay behaves the same whichever
        engine a layout uses. A non-finite ``charge`` gives ``nan`` results on
        every path.
        """
        graphs = getattr(self, "_cuda_graph", None)
        if graphs is not None:
            if stress or hessian:
                self._warn_cuda_graph_fallback("stress or Hessian requested")
            else:
                out = graphs.eval(data, forces=forces, validate_species=validate_species)
                if out is not None:
                    return out
        with cuda_work(getattr(self, "device", None)):
            return self._eval_regular(
                data, forces=forces, stress=stress, hessian=hessian, validate_species=validate_species
            )

    def _eval_regular(
        self, data: dict[str, Any], forces=False, stress=False, hessian=False, *, validate_species: bool = True
    ) -> dict[str, Any]:
        self._validate_finite(data)
        # Species validation — opt-out via validate_species=False.
        if validate_species:
            self._validate_species_and_charge(data)
        # Warn once if the caller requests an open-shell `mult` this model ignores.
        self._maybe_warn_mult_ignored(data)
        if hessian:
            subsystems = self._split_hessian_batch(data)
            if subsystems is not None:
                stack = torch.as_tensor(data["coord"]).ndim == 3
                return self._eval_hessian_batched(
                    subsystems, forces=forces, stress=stress, validate_species=validate_species, stack=stack
                )
        # The simple->dsf PBC auto-switch in prepare_input is scoped to this
        # evaluation: any pending restore is consumed in the finally block, so
        # an exception mid-eval cannot leave the calculator on the switched method.
        self._pbc_coulomb_restore = None
        try:
            if self.inference_kernels and not (stress or hessian) and self._has_stock_steps():
                data = self._prepare_input(data, hessian=False, features_only=False, atom_blocks=True)
            else:
                data = self.prepare_input(data, hessian=hessian)
            if self._packed_empty:
                assert self._packed_layout is not None
                return self._empty_output(data, self._packed_layout, forces=forces, stress=stress, hessian=hessian)

            if hessian and "mol_idx" in data and data["mol_idx"][-1] > 0:
                raise NotImplementedError(
                    "In-call Hessian for hand-flattened multi-molecule input is not supported; "
                    "pass a 3D batch or a mol_idx dict to get per-structure Hessians."
                )
            data = self._evaluate_prepared(data, forces=forces, stress=stress, hessian=hessian)
            data = self.process_output(data)
            return data
        finally:
            self._packed_layout = None
            restore = self._pbc_coulomb_restore
            if restore is not None:
                self._pbc_coulomb_restore = None
                # Keep the DSF-side state (incl. warmed-up adaptive neighbor
                # lists) for the next periodic call before flipping back to the
                # pre-switch method.
                self._auto_dsf_state = self._snapshot_coulomb_state()
                self._restore_coulomb_state(restore)

    @torch.no_grad()
    def extract_features(self, data: dict[str, Any], *, validate_species: bool = True) -> dict[str, Tensor]:
        """Return AIM embeddings and equilibrated partial charges in the caller's atom layout.

        ``data`` uses the same coordinates (Angstrom), numbers, charge (e) and
        ``mult`` conventions as :meth:`eval`, and ``validate_species`` works
        the same way. Single and flattened inputs return ``aim`` shaped
        ``(N, D)`` and ``charges`` shaped ``(N,)``; rectangular batches return
        ``(B, N, D)`` and ``(B, N)``. Spin-polarized models also return
        ``spin_charges`` (alpha minus beta). ``atom_mask`` marks real input
        atoms. Padding supplied by the caller is retained with zero outputs;
        calculator-internal padding is removed. Atom order is never changed.
        Outputs are on the calculator's device in the model's float dtype.

        Only the message-passing network runs: no energy/output heads, external
        physics, or long-range neighbor lists are evaluated. The calculation is
        eager inference without gradients, compilation, or CUDA graph replay.
        Models without ``forward_features`` (including legacy TorchScript),
        models whose output heads overwrite a feature key, and training-mode
        calculators fail explicitly. No input is mutated.
        """
        with cuda_work(getattr(self, "device", None)):
            self._check_feature_model()
            raw_numbers = torch.as_tensor(data["numbers"], device=self.device)
            integral = raw_numbers.dtype != torch.bool and bool(
                (torch.isfinite(raw_numbers) & (raw_numbers >= 0) & (raw_numbers == raw_numbers.to(torch.int64))).all()
            )
            if not integral:
                raise ValueError("Atomic numbers must be nonnegative integers; zero is reserved for padding")
            if validate_species:
                self._validate_species_and_charge(data)
            self._maybe_warn_mult_ignored(data)
            tensors = self.to_input_tensors(data)
            numbers = tensors["numbers"]
            mask, all_real = self._validate_feature_input(data, tensors)
            # The flat mode-1 layout reserves only the model's final dummy row, so
            # caller padding must not be flattened as if it were real atoms. Pack
            # the real atoms for the sparse neighbor builder and restore the
            # caller's layout below. A dense mode-0 batch masks padding itself, and
            # explicit mode-2 lists carry validated per-system padding.
            real: tuple[Tensor, ...] | None = None
            if not all_real and "nbmat" not in tensors:
                coord = tensors["coord"]
                if coord.ndim == 2 or self._flattens_batch(coord.shape[1], periodic=tensors.get("cell") is not None):
                    real = mask.nonzero(as_tuple=True)
                    if coord.ndim == 3:
                        tensors["mol_idx"] = real[0]
                    else:
                        tensors["mol_idx"] = tensors.get("mol_idx", torch.zeros_like(numbers))[real]
                    tensors["coord"] = coord[real]
                    tensors["numbers"] = numbers[real]
            prepared = self._prepare_input(tensors, hessian=False, features_only=True)
            feature_forward = cast(Callable[[dict[str, Tensor]], dict[str, Tensor]], self.model.forward_features)
            return self._align_features(feature_forward(prepared), prepared["numbers"].shape, mask, real)

    def _check_feature_model(self) -> None:
        """Reject calculators and models ``extract_features`` cannot serve faithfully."""
        if self._train or self.model.training:
            raise ValueError("extract_features requires an inference-mode calculator and model")
        if isinstance(self.model, torch.jit.ScriptModule) or not callable(
            getattr(self.model, "forward_features", None)
        ):
            raise NotImplementedError(
                "This model has no supported forward_features interface; use a compatible v2 model"
            )
        # Features are taken before the heads run. A head that rewrites one of
        # them would make eval and extract_features disagree without notice.
        heads = getattr(self.model, "outputs", None)
        clashes = [
            f"{name} writes {key_out!r}"
            for name, head in (heads.named_children() if isinstance(heads, nn.Module) else ())
            if (key_out := getattr(head, "key_out", None)) in _FEATURE_KEYS
        ]
        if clashes:
            raise NotImplementedError(
                f"Output heads overwrite feature outputs ({'; '.join(clashes)}); features taken before "
                "the heads would differ from eval"
            )

    def _validate_feature_input(self, data: dict[str, Any], tensors: dict[str, Tensor]) -> tuple[Tensor, bool]:
        """Check the feature input layout; return the real-atom mask and whether every atom is real."""
        numbers, coord = tensors["numbers"], tensors["coord"]
        if coord.ndim not in (2, 3) or coord.shape[-1] != 3 or numbers.shape != coord.shape[:-1]:
            raise ValueError("Feature coordinates must have shape (N, 3) or (B, N, 3), matching numbers")
        mask = numbers > 0
        nbmat = tensors.get("nbmat")
        # Explicit mode-2 batches may hold systems made only of dummy rows
        # (static-size padding); they get zero outputs. Elsewhere such a system
        # has no atoms left to describe.
        occupied = mask.any() if nbmat is not None and nbmat.ndim == 3 else mask.any(dim=-1).all()
        finite = torch.isfinite(coord).all() & torch.isfinite(tensors["charge"]).all()
        occupied_ok, finite_ok, all_real = torch.stack((occupied, finite, mask.all())).tolist()
        if not occupied_ok:
            raise ValueError("Each input structure must contain at least one real atom")
        if not finite_ok:
            raise ValueError("Feature coordinates and charges must be finite")
        if "mol_idx" in data:
            raw_index = torch.as_tensor(data["mol_idx"], device=self.device)
            if (
                coord.ndim != 2
                or raw_index.shape != numbers.shape
                or not bool(
                    (
                        torch.isfinite(raw_index)
                        & (raw_index >= 0)
                        & (raw_index < numbers.numel())
                        & (raw_index == raw_index.to(torch.int64))
                    ).all()
                )
            ):
                raise ValueError("mol_idx must contain nonnegative integer system indices aligned to flat atoms")
            indices = tensors["mol_idx"]
            groups = torch.unique_consecutive(indices)
            if not torch.equal(groups, torch.arange(groups.numel(), device=self.device)):
                raise ValueError("mol_idx must be grouped, contiguous, and start at zero")
            real_per_system = torch.zeros(groups.numel(), dtype=torch.long, device=self.device).index_add_(
                0, indices, mask.long()
            )
            if not bool((real_per_system > 0).all()):
                raise ValueError("Each mol_idx system must contain a real atom")
        if nbmat is not None and nbmat.ndim == 2:
            if coord.ndim != 2:
                raise ValueError("Explicit mode-1 neighbors need flat (N, 3) coordinates; use a (B, N, M) nbmat")
            self._check_mode1_rows(numbers, nbmat.shape[0])
        return mask, all_real

    @staticmethod
    def _check_mode1_rows(numbers: Tensor, rows: int) -> None:
        """Raise unless flat ``numbers`` fit a caller's ``nbmat`` of ``rows`` rows (costs a D2H sync).

        The model treats the final row as its dummy atom, whatever the
        caller's numbers say, and every earlier row as a real atom.
        """
        mask = numbers > 0
        n_atoms = numbers.numel()
        if n_atoms == rows - 1:  # the calculator appends the dummy
            aligned = mask.all()
        elif n_atoms == rows and rows > 0:  # the caller supplies it
            aligned = mask[:-1].all() & ~mask[-1]
        else:
            aligned = None
        if aligned is None or not bool(aligned):
            raise ValueError(
                "Explicit mode-1 neighbors must list every real atom before one final dummy row; "
                f"got {n_atoms} atoms ({int(mask.sum())} real) for {rows} nbmat rows"
            )

    def _validate_mode1_rows(self, raw_numbers: Any, data: dict[str, Tensor]) -> None:
        """:meth:`_check_mode1_rows` for ``eval``, once per unchanged CUDA ``raw_numbers`` tensor and row count.

        The lists index the caller's rows, so padding cannot be packed away as
        it is when the calculator builds the lists. ``data`` is the flattened
        input; a rectangular batch counts all its rows.

        Only a CUDA tensor is remembered, to save the host read. Mutations of
        it through ``.data``, raw pointers, or external kernels can bypass its
        version counter and are not detected. CPU input is checked on every
        call, because an edit through a shared numpy array bypasses it too.
        """
        rows = data["nbmat"].shape[0]
        on_cuda = isinstance(raw_numbers, Tensor) and raw_numbers.is_cuda
        key = self._numbers_validation_key(raw_numbers) if on_cuda else None
        cached = self._mode1_rows_cache
        if cached is not None and cached[0] == key and cached[1]() is raw_numbers and cached[2] == rows:
            return
        self._check_mode1_rows(data["numbers"], rows)
        if key is not None:
            self._mode1_rows_cache = (key, weakref.ref(raw_numbers), rows)

    @staticmethod
    def _align_features(
        outputs: dict[str, Tensor], model_shape: torch.Size, mask: Tensor, real: tuple[Tensor, ...] | None
    ) -> dict[str, Tensor]:
        """Map model feature outputs back to the caller's atom layout, zeroing every non-real atom.

        ``model_shape`` is the prepared ``numbers`` shape. ``real`` holds the
        real-atom indices when the input was packed, else ``None``.
        """
        result = {"atom_mask": mask}
        for key in _FEATURE_KEYS:
            if key not in outputs:
                if key == "spin_charges":
                    continue
                raise ValueError(f"Feature model omitted required output {key}")
            value = outputs[key]
            if key == "aim":
                valid_shape = (
                    value.ndim == len(model_shape) + 1 and value.shape[:-1] == model_shape and value.shape[-1] > 0
                )
            else:
                valid_shape = value.shape == model_shape
            if not valid_shape:
                raise ValueError(f"Feature model returned a misaligned {key} shape: {tuple(value.shape)}")
            trailing = (value.shape[-1],) if key == "aim" else ()
            flat = value.reshape(-1, *trailing)
            if real is not None:
                value = flat.new_zeros((*mask.shape, *trailing))
                value[real] = flat[: real[0].numel()]
            else:
                value = flat[: mask.numel()].reshape(*mask.shape, *trailing)
                value = value.masked_fill(~(mask.unsqueeze(-1) if trailing else mask), 0)
            result[key] = value
        features = [key for key in result if key != "atom_mask"]
        if not bool(torch.stack([torch.isfinite(result[key]).all() for key in features]).all()):
            bad = [key for key in features if not bool(torch.isfinite(result[key]).all())]
            raise ValueError(f"Feature model returned nonfinite {', '.join(bad)}")
        return result

    def _can_use_inference_kernels(self, data, *, stress=False, hessian=False, model_prepared=False):
        coord = data["coord"]
        return (
            self.inference_kernels
            and not self._train
            and not hessian
            and not stress
            and not self._deterministic
            and coord.device.type == "cuda"
            and coord.dtype == torch.float32
            and not any(isinstance(t, Tensor) and t.requires_grad for t in data.values())
            and not isinstance(self.model, torch.jit.ScriptModule)
            and hasattr(getattr(self.model, "aev", None), "prepare_inference")
            and not any(
                torch.is_inference(t)
                for t in (
                    self.model.aev.rc_s,
                    self.model.aev.eta_s,
                    self.model.aev.shifts_s,
                )
            )
            and (model_prepared or self._compiled_forward is None)
        )

    def _supports_atom_blocks(self) -> bool:
        """Whether the kernels on blocks of atoms (``aimnet.kernels.atom_blocks_wp``) are selected and fit this model.

        They do not form ``d_ij``, ``g_sv`` or a neighbor matrix. So the model must be the stock implementation without
        hooks, as for CUDA-graph replay, and have the size of the released models. Checked again when the model changes.
        """
        if (
            not self.inference_kernels
            or self._deterministic
            or torch.device(self.device).type != "cuda"
            or torch.is_autocast_enabled("cuda")  # the kernels compute in float32
        ):
            return False
        roots = (self.model, self.external_coulomb, self.external_dftd3)
        contract = self._atom_block_contract
        if contract is None or any(a is not b for a, b in zip(contract[1], roots, strict=True)):
            contract = self._atom_block_contract = (ModelContract(*roots), roots)
        token = contract[0].snapshot()
        if token is None:
            return False
        if self._atom_block_support[0] != token:
            self._atom_block_support = (token, self._has_atom_block_kernels())
        return self._atom_block_support[1]

    def _has_atom_block_kernels(self) -> bool:
        if cuda_graph_platform_problem() is not None or atom_blocks_dependency_problem() is not None:
            return False
        from aimnet.kernels import WARP_CUDA_AVAILABLE
        from aimnet.kernels.conv_sv_blocks_wp import supports_convolutions  # type: ignore[attr-defined]
        from aimnet.kernels.dftd3_blocks_wp import supports_tables  # type: ignore[attr-defined]
        from aimnet.kernels.mlp_blocks_wp import supports_mlp  # type: ignore[attr-defined]

        model: Any = self.model
        d3, sr = self.external_dftd3, model.outputs._modules.get("srcoulomb")
        ranges = [model.aev.rc_s] + ([] if sr is None else [sr.rc])
        tensors = [t for m in (model, d3) if m is not None for t in (*m.parameters(), *m.buffers())]
        return (
            WARP_CUDA_AVAILABLE
            # The kernels read pointers. A module that was assigned later can be on another device.
            and len({t.device for t in tensors}) == 1
            and supports_convolutions(model.conv_a, model.conv_q, model.aev)
            and model.afv.weight.dtype == torch.float32
            and all(supports_mlp(mlp) for mlp in model.mlps)
            # The block reduction sums exactly one energy per atom.
            and supports_mlp(model.outputs.energy_mlp.mlp, scalar_output=True)
            and all(rc.dtype == torch.float32 and float(rc) <= self._nblist.cutoff for rc in ranges)
            and (
                d3 is None or (d3.rcov.dtype == d3.r4r2.dtype == torch.float32 and supports_tables(d3.c6ab, d3.cn_ref))
            )
        )

    def _has_stock_steps(self) -> bool:
        """Whether neither a subclass nor the instance replaces one of ``_EVALUATION_STEPS``."""
        return all(getattr(getattr(self, name), "__func__", None) is step for name, step in _EVALUATION_STEPS.items())

    def _can_use_atom_blocks(self, data: dict[str, Tensor]) -> bool:
        return (
            self._can_use_inference_kernels(data)
            and data.get("cell") is None
            and "nbmat" not in data
            and (self.external_coulomb is None or self._coulomb_cutoff == math.inf)
            # Other intermediate results of the model are not formed.
            and {*self.keys_out} <= {"energy", "charges", "spin_charges", "forces", "hessian", "stress", "aim"}
            and self._supports_atom_blocks()
        )

    @torch.inference_mode(False)  # never inference tensors: the buffers are kept for later differentiable calls
    @torch.no_grad()
    def _add_atom_blocks(self, data: dict[str, Tensor], sizes: tuple[int, ...]) -> None:
        """Blocks of atoms with neighbor lists for a regular call, which are rebuilt with more room if they overflow."""
        from .neighbor_buffers import ReusableAtomBlocks

        coord, numbers = data["coord"].detach().flatten(0, -2), data["numbers"].flatten().to(torch.int64)
        dense, cutoff = data["coord"].ndim == 3, float(self._nblist.cutoff)
        padded = dense and self._has_padding(data)
        # Kernels of the last call may still read its buffers, so another stream and a shallow copy get new ones.
        stream = torch.cuda.current_stream(coord.device).cuda_stream
        layout = (sizes, coord.shape[0], padded, cutoff, coord.device, stream, id(self))
        buffers = self._atom_block_buffers[1] if self._atom_block_buffers[0] == layout else None
        capacity = min(max(sizes), 128) if buffers is None else buffers.capacity
        while True:
            if buffers is None:
                buffers = ReusableAtomBlocks(cutoff, sizes, coord.shape[0], capacity, coord.device, padded)
            blocks = buffers.fill(coord, numbers)
            longest = int(buffers.counts.max())
            if longest <= capacity:
                break
            capacity = buffers.capacity_for(longest, max(sizes))
            buffers = None
        self._atom_block_buffers = (layout, buffers)
        data["_atom_blocks"] = blocks  # type: ignore[assignment]
        if self.external_dftd3 is not None:
            pairs = float(self.external_dftd3.smoothing_off) if dense else _packed_d3_cutoff(self)
            data["_dftd3_pair_cutoff"] = torch.tensor(pairs, dtype=torch.float64, device="cpu")

    def _evaluate_prepared(self, data, *, forces=False, stress=False, hessian=False, model_prepared=False):
        """Shared model, external physics and derivative evaluation.

        CUDA graph adapters only prepare static-layout inputs. They call this
        same implementation instead of reproducing the neural network or E/F.
        ``model_prepared`` means masks/dtypes have already been prepared; the
        public regular path still invokes the model's ordinary ``forward``.
        """
        kernels = self._can_use_inference_kernels(data, stress=stress, hessian=hessian, model_prepared=model_prepared)
        if kernels:
            aev = self.model.aev
            token = tuple((id(t), t._version) for t in (aev.rc_s, aev.eta_s, aev.shifts_s))
            cached = self._inference_aev_cache
            if cached is None or cached[0] != token:
                constants = aev.prepare_inference()
                with torch.inference_mode(False):
                    basis = torch.cat((constants[:2], aev.shifts_s.detach().to("cpu")))
                cached = (token, constants, basis)
                self._inference_aev_cache = cached
            data["_inference_kernels"] = torch.tensor(True)
            data["_aev_inference_constants"] = cached[1]
            data["_block_basis"] = cached[2]
        if model_prepared:
            # Captured intermediates must not escape into calculator state.
            data, saved, _ = derivatives.set_grad_tensors(
                data,
                forces=forces,
                stress=stress,
                hessian=hessian,
                dftd3_differentiable=getattr(self, "_embedded_tabulated_dftd3", False),
            )
        else:
            data = self.set_grad_tensors(data, forces=forces, stress=stress, hessian=hessian)
            saved = self._saved_for_grad
        # Only when a backward through ConvSV can run; Hessians keep the atomic kernels.
        if (
            self._deterministic
            and not hessian
            and (
                forces or stress or self._train or any(isinstance(t, Tensor) and t.requires_grad for t in data.values())
            )
        ):
            self._add_nbmat_transpose(data)
        if model_prepared:
            data = self.model.forward_prepared(data)
        elif isinstance(self.model, torch.jit.ScriptModule):
            with torch.jit.optimized_execution(False):
                data = self.model(data)
        elif self._compiled_forward is not None and not hessian:
            data = self._compiled_forward(data)
        else:
            data = self.model(data)
        data, terms = self._run_external_modules(
            data,
            forces=forces or hessian,
            stress=stress,
            hessian=hessian,
            use_static_cache=not model_prepared,
        )
        if not model_prepared:
            return self.get_derivatives(data, forces=forces, stress=stress, hessian=hessian, coulomb_terms=terms)
        return derivatives.get_derivatives(
            data,
            forces=forces,
            stress=stress,
            hessian=hessian,
            coulomb_terms=terms,
            saved_for_grad=saved,
            create_graph=hessian or self._train,
        )

    def _run_external_modules(
        self,
        data: dict[str, Tensor],
        *,
        forces: bool = False,
        stress: bool = False,
        hessian: bool = False,
        use_static_cache: bool = True,
    ) -> tuple[dict[str, Tensor], ExternalDerivativeTerms | None]:
        """Run external Coulomb and DFTD3 modules if attached.

        External backends return ``(data, terms)`` when explicit force/virial
        derivatives are requested. Ewald/PME are energy-in-graph and never
        return explicit terms; DSF switches to its differentiable torch path
        for force/stress training.
        """
        coulomb_terms = None
        deterministic = getattr(self, "_deterministic", False)
        if self.external_coulomb is not None:
            # Ewald and PME are always energy-in-graph now; the flag selects
            # the DSF closed-form torch path for force/stress training.
            training_derivatives = (
                self.external_coulomb.method == "dsf" and getattr(self, "_train", False) and (forces or stress)
            )
            if deterministic:
                if self.external_coulomb.method == "dsf":
                    # Torch DSF path: deterministic reductions, energy stays in
                    # the autograd graph so forces/stress come from autograd.
                    training_derivatives = True
                elif self.external_coulomb.method in ("ewald", "pme") and not self._warned_deterministic_lr:
                    warnings.warn(
                        "deterministic=True does not cover the Ewald/PME Coulomb kernels; "
                        "their outputs remain subject to run-to-run float32 accumulation noise.",
                        stacklevel=2,
                    )
                    self._warned_deterministic_lr = True
            kwargs: dict[str, Any] = {
                "compute_forces": forces,
                "compute_virial": stress,
                "training_derivatives": training_derivatives,
                "hessian": hessian,
            }
            result = self.external_coulomb(data, **kwargs)
            if forces or stress:
                data, coulomb_terms = result
            else:
                data = result

        dftd3_terms = None
        if self.external_dftd3 is not None:
            coord = data.get("coord")
            dftd3_energy_graph = (
                hessian
                or deterministic
                or (not forces and not stress and isinstance(coord, Tensor) and coord.requires_grad)
            )
            if dftd3_energy_graph:
                data = self.external_dftd3(data, hessian=True)
            else:
                cache_key = (
                    self._static_dftd3_cache_key(
                        data,
                        forces=forces,
                        stress=stress,
                        hessian=hessian,
                        dftd3_energy_graph=dftd3_energy_graph,
                    )
                    if use_static_cache
                    else None
                )
                cached = self._get_static_dftd3_cache(cache_key) if cache_key is not None else None
                if cached is not None:
                    data, dftd3_terms = self._apply_static_dftd3_cache(data, cached, forces=forces)
                else:
                    data_before_dftd3 = dict(data)
                    result = self.external_dftd3(
                        data,
                        compute_forces=forces,
                        compute_virial=stress,
                    )
                    if forces or stress:
                        data, dftd3_terms = result
                    else:
                        data = result
                    if cache_key is not None:
                        self._remember_static_dftd3(cache_key, data_before_dftd3, data, dftd3_terms)

        return data, _combine_external_terms(coulomb_terms, dftd3_terms)

    def prepare_input(self, data: dict[str, Any], *, hessian: bool = False) -> dict[str, Tensor]:
        return self._prepare_input(data, hessian=hessian, features_only=False)

    def _prepare_input(
        self, data: dict[str, Any], *, hessian: bool, features_only: bool, atom_blocks: bool = False
    ) -> dict[str, Tensor]:
        """Convert, flatten and build neighbor lists for one evaluation.

        ``features_only`` prepares the message-passing network alone, for
        ``extract_features``: no streaming-Coulomb ranges, Coulomb method
        switching, static neighbor-list cache, or long-range lists.
        With ``atom_blocks``, supported input gets blocks of atoms in place of
        every neighbor matrix; only ``_evaluate_prepared`` can evaluate those.
        """
        raw_data = data
        self._static_input_cache_key = None
        self._static_input_cache_refs = None
        caller_had_mol_idx = raw_data.get("mol_idx") is not None
        caller_had_nbmat = raw_data.get("nbmat") is not None
        data = self.to_input_tensors(data)
        # Only rectangular/nonperiodic inputs establish uniform system ranges
        # for the optional streaming Coulomb primitive. Ragged mol_idx inputs
        # have none; blocks of atoms carry their own ranges.
        if (
            not features_only
            and self.inference_kernels
            and "mol_idx" not in data
            and "nbmat" not in data
            and data.get("cell") is None
            and self._coulomb_cutoff == float("inf")
            and bool((data["numbers"] > 0).all())
        ):
            data["_inference_atoms_per_system"] = torch.tensor(data["coord"].shape[-2])
        # Single validation chokepoint on the freshly converted dict; the mark
        # tells the model's prepare_input not to repeat it.
        nbops.validate_mode2_input(data)
        nbops.mark_mode2_validated(data)
        data = self.mol_flatten(data, hessian=hessian)
        if not features_only and caller_had_nbmat and data["nbmat"].ndim == 2 and data["coord"].ndim == 2:
            self._validate_mode1_rows(raw_data["numbers"], data)
        if (
            not features_only
            and data.get("cell") is not None
            and self._coulomb_method == "simple"
            and not self._has_embedded_simple_coulomb
        ):
            warnings.warn(
                "Switching to DSF Coulomb for PBC for this evaluation; "
                "call set_lrcoulomb_method() to select a periodic method persistently.",
                stacklevel=1,
            )
            # Scope the auto-switch to the current evaluation: eval() restores
            # this snapshot in its finally block, so one periodic call does not
            # permanently flip a gas-phase calculator off its trained "simple"
            # full Coulomb. Explicit set_lrcoulomb_method() calls stay persistent.
            prev_coulomb_state = self._snapshot_coulomb_state()
            if self._auto_dsf_state is not None:
                # Reuse the DSF-side state (incl. warmed-up adaptive neighbor
                # lists) from the previous auto-switch instead of rebuilding it
                # on every periodic step.
                self._restore_coulomb_state(self._auto_dsf_state)
            else:
                self.set_lrcoulomb_method("dsf")
            self._pbc_coulomb_restore = prev_coulomb_state
        if (
            not features_only
            and not self._packed_empty
            and self._coulomb_method in ("ewald", "pme")
            and data.get("cell") is None
        ):
            raise ValueError(
                f"Coulomb method '{self._coulomb_method}' requires a periodic 'cell' "
                "in the input data. Provide a (3,3) or (B,3,3) cell tensor, or switch "
                "to a non-periodic method via set_lrcoulomb_method('simple' | 'dsf')."
            )
        if (
            not features_only
            and not self._packed_empty
            and self._embedded_ewald_pme_accuracy is not None
            and self._coulomb_method in ("ewald", "pme")
            and data.get("cell") is not None
            and not bool(normalize_pbc(data.get("pbc"), data["cell"], self.device).all().item())
        ):
            raise ValueError(
                f"Embedded Coulomb method '{self._coulomb_method}' requires full 3D periodic "
                "boundary conditions (all pbc flags True)."
            )
        if not features_only and not self._packed_empty:
            self._reject_unsupported_periodic_lr(data.get("cell"), data.get("pbc"))
        blocks: tuple[int, ...] | None = None
        if atom_blocks and not self._packed_empty and self._can_use_atom_blocks(data):
            blocks = self._structure_sizes(data)
        # Nothing to build when the whole input is padding; the caller returns zeros.
        if data["coord"].ndim == 2 and not self._packed_empty:
            if blocks is not None:
                # The layout stays packed (mode 1); the pairs are in the lists of the blocks.
                data["nbmat"] = data["numbers"].new_empty((data["coord"].shape[0] + 1, 0), dtype=torch.int32)
            # Skip neighbor list calculation if already provided
            if "nbmat" not in data:
                streaming = "_inference_atoms_per_system" in data and self._can_use_inference_kernels(
                    data, hessian=hessian
                )
                cache_key = (
                    None
                    if features_only
                    else self._static_nbmat_cache_key(
                        raw_data,
                        data,
                        hessian=hessian,
                        caller_had_mol_idx=caller_had_mol_idx,
                        caller_had_nbmat=caller_had_nbmat,
                    )
                )
                if cache_key is not None:
                    cache_key = (*cache_key, streaming)
                self._static_input_cache_key = cache_key
                self._static_input_cache_refs = self._static_tensor_refs(raw_data) if cache_key is not None else None
                cached = self._get_static_nbmat_cache(cache_key, raw_data) if cache_key is not None else None
                if cached is not None and "nbmat" in cached:
                    data.update(cached)
                else:
                    if features_only:
                        _build_short_range_nbmat(self, data)
                    else:
                        data = self.make_nbmat(data, streaming_coulomb=streaming)
                    if cache_key is not None:
                        self._remember_static_nbmat(cache_key, raw_data, data)
            data = self.pad_input(data)
        if blocks is not None:
            self._add_atom_blocks(data, blocks)
        if self._deterministic:
            # Neighbor gathers and per-molecule sums read this to take their fixed-order forms.
            data["_deterministic"] = torch.tensor(True)
        return data

    @staticmethod
    def _structure_sizes(data: dict[str, Tensor]) -> tuple[int, ...] | None:
        """Rows of every structure, or None if a structure has none."""
        if data["coord"].ndim == 3:
            return (data["coord"].shape[1],) * data["coord"].shape[0]
        sizes = tuple(torch.bincount(data["mol_idx"].to(torch.long)).tolist())
        return sizes if min(sizes) > 0 else None

    @staticmethod
    def _add_nbmat_transpose(data: dict[str, Tensor]) -> None:
        """Store the CSR transpose of the packed ``nbmat`` beside it for the deterministic Warp ConvSV backward.

        With it, the backward gathers each atom's gradient in a fixed order
        instead of accumulating it with atomics.
        """
        nbmat = data.get("nbmat")
        if nbmat is None or nbmat.device.type != "cuda" or nbmat.ndim != 2 or data["coord"].ndim != 2:
            return
        from aimnet.kernels import WARP_CUDA_AVAILABLE, conv_sv_2d_sp_transpose

        if WARP_CUDA_AVAILABLE:
            data["_nbmat_csr_ptr"], data["_nbmat_csr_idx"] = conv_sv_2d_sp_transpose(nbmat, nbmat.shape[0])

    def _static_nbmat_cache_key(
        self,
        raw_data: dict[str, Any],
        data: dict[str, Tensor],
        *,
        hessian: bool,
        caller_had_mol_idx: bool,
        caller_had_nbmat: bool,
    ) -> tuple[Any, ...] | None:
        """Return a cache key for exact static CUDA neighbor-list reuse."""
        if (
            not self.cache_static
            or hessian
            or caller_had_mol_idx
            or caller_had_nbmat
            or self._batch is not None
            or (self._packed_layout is not None and len(self._packed_layout.shape) == 2)
            or data.get("cell") is not None
            or data["coord"].ndim != 2
            or torch.device(self.device).type != "cuda"
        ):
            return None

        raw_coord = raw_data.get("coord")
        raw_numbers = raw_data.get("numbers")
        coord_key = self._tensor_identity_key(raw_coord)
        numbers_key = self._tensor_identity_key(raw_numbers)
        if coord_key is None or numbers_key is None:
            return None

        return (
            "static-nbmat-v1",
            coord_key,
            numbers_key,
            int(data["coord"].shape[0]),
            float(self.cutoff),
            None if self.cutoff_lr is None else float(self.cutoff_lr),
            self._coulomb_method,
            None if self._coulomb_cutoff is None else float(self._coulomb_cutoff),
            float(self._dftd3_cutoff),
            int(self._max_mol_size),
            self.external_coulomb is not None,
            self.external_dftd3 is not None,
            self._nblist_lr is not None,
            self._nblist_coulomb is not None,
            self._nblist_dftd3 is not None,
        )

    _tensor_identity_key = staticmethod(StaticInputCache.tensor_identity_key)
    _static_tensor_refs = staticmethod(StaticInputCache.tensor_refs)

    def _get_static_nbmat_cache(self, cache_key: tuple[Any, ...], raw_data: dict[str, Any]) -> dict[str, Tensor] | None:
        return self._static_cache.get_nbmat(cache_key, raw_data)

    def _remember_static_nbmat(
        self,
        cache_key: tuple[Any, ...],
        raw_data: dict[str, Any],
        data: dict[str, Tensor],
    ) -> None:
        self._static_cache.remember_nbmat(cache_key, raw_data, data)

    def _static_dftd3_cache_key(
        self,
        data: dict[str, Tensor],
        *,
        forces: bool,
        stress: bool,
        hessian: bool,
        dftd3_energy_graph: bool,
    ) -> tuple[Any, ...] | None:
        if (
            not getattr(self, "cache_static", False)
            or getattr(self, "_train", False)
            or stress
            or hessian
            or dftd3_energy_graph
            or getattr(self, "_static_input_cache_key", None) is None
            or getattr(self, "_static_input_cache_refs", None) is None
            or self.external_dftd3 is None
            or data.get("cell") is not None
        ):
            return None
        return (
            "static-dftd3-v1",
            self._static_input_cache_key,
            bool(forces),
            str(data["coord"].dtype),
            str(data["coord"].device),
            float(self.external_dftd3.s6),
            float(self.external_dftd3.s8),
            float(self.external_dftd3.a1),
            float(self.external_dftd3.a2),
            float(self.external_dftd3.smoothing_on),
            float(self.external_dftd3.smoothing_off),
            self.external_dftd3.key_out,
        )

    def _get_static_dftd3_cache(self, cache_key: tuple[Any, ...]) -> dict[str, Any] | None:
        return self._static_cache.get_dftd3(cache_key, getattr(self, "_static_input_cache_refs", None))

    def _apply_static_dftd3_cache(
        self,
        data: dict[str, Tensor],
        cached: dict[str, Any],
        *,
        forces: bool,
    ) -> tuple[dict[str, Tensor], ExternalDerivativeTerms | None]:
        assert self.external_dftd3 is not None
        key_out = self.external_dftd3.key_out
        energy_delta = cached["energy_delta"].to(device=data["coord"].device)
        if key_out in data:
            data[key_out] = data[key_out].double() + energy_delta.double()
        else:
            data[key_out] = energy_delta.double()

        terms = None
        if forces:
            force = cached.get("forces")
            terms = ExternalDerivativeTerms(forces=None if force is None else force.to(device=data["coord"].device))
        return data, terms

    def _remember_static_dftd3(
        self,
        cache_key: tuple[Any, ...],
        data_before: dict[str, Tensor],
        data_after: dict[str, Tensor],
        terms: ExternalDerivativeTerms | None,
    ) -> None:
        current_refs = getattr(self, "_static_input_cache_refs", None)
        if current_refs is None or self.external_dftd3 is None:
            return
        key_out = self.external_dftd3.key_out
        energy_after = data_after.get(key_out)
        if not isinstance(energy_after, Tensor):
            return
        energy_before = data_before.get(key_out)
        if isinstance(energy_before, Tensor):
            energy_delta = energy_after - energy_before.to(dtype=energy_after.dtype, device=energy_after.device)
        else:
            energy_delta = energy_after

        cached: dict[str, Any] = {"energy_delta": energy_delta.detach()}
        if terms is not None and isinstance(terms.forces, Tensor):
            cached["forces"] = terms.forces.detach()
        self._static_cache.store_dftd3(cache_key, current_refs, cached)

    def _clear_static_nbmat_cache(self) -> None:
        self._static_cache.clear()

    def process_output(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        if data["coord"].ndim == 2:
            data = self.unpad_output(data)
        data = self.mol_unflatten(data)
        data = self.keep_only(data)
        return data

    def _split_hessian_batch(self, data: dict[str, Any]) -> list[dict[str, Any]] | None:
        """Return per-structure sub-inputs for a batched Hessian request, or None
        when the input is a single structure (handled by the normal path).

        Recognized batched forms:
          * 3D ``coord`` of shape (B, N, 3) with B > 1, and
          * flat 2D ``coord`` with a ``mol_idx`` spanning more than one molecule.

        The input passes the same checks and broadcasts as a plain evaluation
        before it is split. Afterwards no subsystem could tell that, for
        example, the batch had more cells than systems.
        """
        coord = torch.as_tensor(data["coord"])
        flat = coord.ndim == 2 and data.get("mol_idx") is not None
        if not flat and (coord.ndim != 3 or coord.shape[0] <= 1):
            return None
        mol_idx = torch.as_tensor(data["mol_idx"]) if flat else None
        tensors = self.to_input_tensors(data)
        if mol_idx is None:
            n_systems = coord.shape[0]
        elif data.get("nbmat") is None:
            n_systems = self._read_mol_idx(tensors)[0]
        else:
            n_systems = int(mol_idx.max()) + 1 if mol_idx.numel() else 0
        if n_systems <= 1:
            return None  # prepare_input runs the same checks
        # Reject invalid mode-2 input before any re-indexed subsystem runs.
        nbops.validate_mode2_input(tensors)
        data = {**data, **self._per_system_rows(tensors, n_systems)}
        return self._split_batch_dim(data, n_systems) if mol_idx is None else self._split_mol_idx(data, mol_idx)

    def _per_system_rows(self, tensors: dict[str, Tensor], n_systems: int) -> dict[str, Tensor | None]:
        """Return ``charge``, ``mult``, ``cell`` and ``pbc`` with one row per system, or None where absent.

        The Hessian split indexes the rows without looking at their shapes, so
        it cannot take a shared ``(3,)`` ``pbc`` of three systems for three
        rows. The checks and broadcasts are those of ``mol_flatten``; a wrong
        row count raises. ``pbc`` is ignored without a cell. ``tensors`` is
        modified in place.
        """
        self._broadcast_per_system(tensors, n_systems)
        self._check_periodic_counts(tensors, n_systems)
        self._broadcast_cell(tensors, n_systems)
        cell, pbc = tensors.get("cell"), tensors.get("pbc")
        if cell is None:
            pbc = None
        elif pbc is not None:
            if pbc.ndim == 2 and pbc.shape[0] == 1:
                pbc = pbc[0]  # shared, also when every system has its own cell
            pbc = normalize_pbc(pbc, cell, self.device)
        return {"charge": tensors["charge"], "mult": tensors.get("mult"), "cell": cell, "pbc": pbc}

    def _split_batch_dim(self, data: dict[str, Any], B: int) -> list[dict[str, Any]]:
        """Slice a (B, ...) batched input into B single-structure dicts.

        ``charge``, ``mult``, ``cell`` and ``pbc`` must have one row per
        structure, see :meth:`_per_system_rows`.
        """
        subs: list[dict[str, Any]] = []
        primary_nbmat = data.get("nbmat")
        mode2 = primary_nbmat is not None and torch.as_tensor(primary_nbmat).ndim == 3
        for b in range(B):
            sub: dict[str, Any] = {}
            # Suffixes that alias one caller object keep aliasing in the
            # subsystem, so its validation and mask preparation dedup as well.
            sliced: list[tuple[Any, Tensor]] = []
            for k, v in data.items():
                if v is None:
                    continue
                if k in ("coord", "numbers", "cell", "pbc"):
                    value = torch.as_tensor(v)
                    sub[k] = value[b : b + 1] if mode2 else value[b]
                elif k in ("charge", "mult"):
                    sub[k] = v[b]
                elif k.startswith(("nbmat", "shifts")):
                    memo = next((value for previous, value in sliced if v is previous), None)
                    if memo is not None:
                        sub[k] = memo
                        continue
                    t = torch.as_tensor(v)
                    if k.startswith("nbmat"):
                        t = t[b : b + 1]
                        if t.ndim == 3:
                            sentinel = B * t.shape[1]
                            singleton_sentinel = t.shape[1]
                            usable = t != sentinel
                            t = torch.where(usable, t - b * t.shape[1], torch.full_like(t, singleton_sentinel))
                    elif t.ndim >= 3:
                        t = t[b : b + 1]
                    sliced.append((v, t))
                    sub[k] = t
                elif k == "mol_idx":
                    continue
                else:
                    sub[k] = v
            subs.append(sub)
        return subs

    def _split_mol_idx(self, data: dict[str, Any], mol_idx: Tensor) -> list[dict[str, Any]]:
        """Split a flat, ``mol_idx``-tagged input into one dict per molecule.

        ``charge``, ``mult``, ``cell`` and ``pbc`` must have one row per
        molecule, see :meth:`_per_system_rows`.
        """
        coord = torch.as_tensor(data["coord"])
        numbers = torch.as_tensor(data["numbers"])
        per_system = {key: data[key] for key in ("charge", "mult", "cell", "pbc") if data.get(key) is not None}
        num_molecules = int(mol_idx.max()) + 1
        subs: list[dict[str, Any]] = []
        for m in range(num_molecules):
            sel = mol_idx == m
            rows = {key: value[m] for key, value in per_system.items()}
            subs.append({"coord": coord[sel], "numbers": numbers[sel], **rows})
        return subs

    def _snapshot_coulomb_state(self) -> dict[str, Any]:
        """Snapshot the Coulomb-method state mutated by :meth:`set_lrcoulomb_method`.

        Used to scope the automatic simple->dsf PBC switch to a single
        evaluation. Neighbor-list objects are captured by reference (not
        copied), so swapping states back and forth preserves their adaptive
        ``max_neighbors`` warm-up on both sides.
        """
        attrs = (
            "_coulomb_method",
            "_coulomb_cutoff",
            "cutoff_lr",
            "_lr_nblist_is_all_pairs",
            "_nblist_lr",
            "_nblist_dftd3",
            "_nblist_coulomb",
        )
        state: dict[str, Any] = {name: getattr(self, name, _SENTINEL) for name in attrs}
        if self.external_coulomb is not None:
            state["_external_coulomb_attrs"] = {
                name: getattr(self.external_coulomb, name, _SENTINEL)
                for name in ("method", "dsf_alpha", "dsf_rc", "ewald_accuracy")
            }
        else:
            state["_external_coulomb_attrs"] = _SENTINEL
        return state

    def _restore_coulomb_state(self, state: dict[str, Any]) -> None:
        """Apply state captured by :meth:`_snapshot_coulomb_state`.

        Non-destructive on ``state`` — the memoized DSF-side snapshot is
        re-applied on every periodic call.
        """
        external_attrs = state.get("_external_coulomb_attrs", _SENTINEL)
        for name, val in state.items():
            if name == "_external_coulomb_attrs":
                continue
            if val is _SENTINEL:
                if hasattr(self, name):
                    delattr(self, name)
            else:
                setattr(self, name, val)
        if external_attrs is not _SENTINEL and self.external_coulomb is not None:
            for name, val in external_attrs.items():
                if val is _SENTINEL:
                    if hasattr(self.external_coulomb, name):
                        delattr(self.external_coulomb, name)
                else:
                    setattr(self.external_coulomb, name, val)

    def _snapshot_eval_state(self) -> dict[str, Any]:
        """Snapshot mutable calculator state touched by nested eval-style calls."""
        shallow_attrs = (
            "_batch",
            "_packed_layout",
            "_max_mol_size",
            "_static_input_cache_key",
            "_static_input_cache_refs",
            "_saved_for_grad",
            # set without a warning by the subsystems of a CUDA Hessian batch
            "_mult_ignored_checked",
            "_coulomb_method",
            "_coulomb_cutoff",
            "cutoff_lr",
        )
        copied_attrs = ("_nblist_lr", "_nblist_dftd3", "_nblist_coulomb")
        state = {name: getattr(self, name, _SENTINEL) for name in shallow_attrs}
        for name in copied_attrs:
            val = getattr(self, name, _SENTINEL)
            state[name] = _SENTINEL if val is _SENTINEL else copy.deepcopy(val)
        if self.external_coulomb is not None:
            state["_external_coulomb_attrs"] = {
                name: getattr(self.external_coulomb, name, _SENTINEL)
                for name in ("method", "dsf_alpha", "dsf_rc", "ewald_accuracy")
            }
        else:
            state["_external_coulomb_attrs"] = _SENTINEL
        return state

    def _restore_eval_state(self, state: dict[str, Any]) -> None:
        """Restore state captured by :meth:`_snapshot_eval_state`."""
        external_attrs = state.pop("_external_coulomb_attrs", _SENTINEL)
        for name, val in state.items():
            if val is _SENTINEL:
                if hasattr(self, name):
                    delattr(self, name)
            else:
                setattr(self, name, val)
        if external_attrs is not _SENTINEL and self.external_coulomb is not None:
            for name, val in external_attrs.items():
                if val is _SENTINEL:
                    if hasattr(self.external_coulomb, name):
                        delattr(self.external_coulomb, name)
                else:
                    setattr(self.external_coulomb, name, val)

    def _eval_hessian_batched(
        self,
        subsystems: list[dict[str, Any]],
        *,
        forces: bool,
        stress: bool,
        validate_species: bool,
        stack: bool = True,
    ) -> dict[str, Any]:
        """Run the single-structure Hessian path on each subsystem and collect.

        When ``stack`` is True and every subsystem yields the same shape for a
        key, that key is stacked along a new leading batch dim; otherwise (ragged
        or ``stack=False``) the per-subsystem values are returned as a list.
        Multi-molecule (``mol_idx``) inputs always use ``stack=False`` because the
        molecules are independent and generally ragged. A ``mol_idx`` system
        without any row has zero energy and empty per-atom outputs.
        """
        request = {"forces": forces, "stress": stress, "hessian": True}

        def evaluate(sub: dict[str, Any]) -> dict[str, Any]:
            if not stack and "coord" in sub and not len(sub["coord"]):
                return self._empty_output(
                    self.to_input_tensors(sub), _PackedLayout.without_atoms(self.device), **request
                )
            return self.eval(sub, validate_species=validate_species, **request)

        # Recursive eval(...) mutates instance scratch state (_batch, cache
        # keys, _saved_for_grad, ...). Each inner eval scopes the simple->dsf
        # PBC auto-switch itself; snapshot and restore the rest so a batched
        # call leaves the calculator unmodified.
        eval_state = self._snapshot_eval_state()
        try:
            results = [evaluate(sub) for sub in subsystems]
        finally:
            self._restore_eval_state(eval_state)
        self._align_outputs(results)
        out: dict[str, Any] = {}
        for k in results[0]:
            vals = [r[k] for r in results]
            if stack and all(isinstance(v, Tensor) for v in vals) and all(v.shape == vals[0].shape for v in vals):
                out[k] = torch.stack(vals, dim=0)
            else:
                out[k] = vals
        return out

    def _align_outputs(self, results: list[dict[str, Any]]) -> None:
        """Give every structure of a Hessian batch the same outputs, in place.

        A structure without real atoms never reaches the model, so it lacks
        outputs that only some models have, such as ``energy_std``; it gets
        zeros, shaped like the quantity itself for a ``_std`` output. The
        dummy row that an unpadded structure keeps on its per-atom ``_std``
        outputs is dropped when another structure has none.
        """
        for key in dict.fromkeys(k for result in results for k in result):
            quantity = key.removesuffix("_std")
            evaluated = next(result[key] for result in results if key in result)
            for result in results:
                if key not in result:
                    result[key] = torch.zeros_like(result.get(quantity, evaluated))
            if key == quantity or quantity not in self.atom_feature_keys:
                continue
            if any(len(result[key]) == len(result[quantity]) for result in results):
                for result in results:
                    result[key] = result[key][: len(result[quantity])]

    def to_input_tensors(self, data: dict[str, Any]) -> dict[str, Tensor]:
        ret = {}
        for k in self.keys_in:
            if k not in data:
                raise KeyError(f"Missing key {k} in the input data")
            t = torch.as_tensor(data[k], device=self.device, dtype=self.keys_in[k])
            # Preserve autograd graph when caller sets requires_grad=True (e.g. for external Hessian computation).
            # Otherwise detach to prevent unintended gradient accumulation in optimization loops.
            if not (isinstance(data[k], Tensor) and data[k].requires_grad):
                t = t.detach()
            ret[k] = t
        # Neighbor matrices and shifts that alias one caller object stay one
        # tensor after conversion, so mode-2 validation and mask preparation
        # can recognize the alias and run once per distinct pair.
        neighbor_memo: list[tuple[Any, Tensor]] = []
        neighbor_keys = {f"nbmat{suffix}" for suffix in nbops.NBMAT_SUFFIXES}
        shift_keys = {f"shifts{suffix}" for suffix in nbops.NBMAT_SUFFIXES}
        for k in self.keys_in_optional:
            if k in data and data[k] is not None:
                if k in neighbor_keys or k in shift_keys:
                    source = data[k]
                    t = next((value for previous, value in neighbor_memo if source is previous), None)
                    if t is None:
                        if k in shift_keys:
                            t = torch.as_tensor(source, device=self.device, dtype=self.keys_in_optional[k])
                        else:
                            # Neighbor matrices keep the caller's integer dtype:
                            # validation has to see it to reject a sentinel B*N
                            # that would overflow the int32 the kernels take.
                            t = torch.as_tensor(source, device=self.device)
                        if not (isinstance(source, Tensor) and source.requires_grad):
                            t = t.detach()
                        neighbor_memo.append((source, t))
                else:
                    t = torch.as_tensor(data[k], device=self.device, dtype=self.keys_in_optional[k])
                    if not (isinstance(data[k], Tensor) and data[k].requires_grad):
                        t = t.detach()
                ret[k] = t
        # Ensure all tensors have at least 1D shape for consistent batch processing
        for k, v in ret.items():
            if v.ndim == 0:
                ret[k] = v.unsqueeze(0)
        return ret

    @staticmethod
    def _broadcast_per_system(data: dict[str, Tensor], n_systems: int) -> None:
        """Expand a shared scalar ``charge``/``mult`` to one entry per system.

        Compiled inference sizes per-molecule reductions from ``charge``'s
        length, so every system needs its own entry. ``repeat`` keeps any
        caller autograd link on the shared value and gives contiguous
        storage: a stride-0 ``expand`` view would change the compiled input
        metadata and cost one extra graph.
        """
        for key in ("charge", "mult"):
            value = data.get(key)
            if value is None or value.shape[0] == n_systems:
                continue
            if value.shape[0] != 1:
                raise ValueError(
                    f"'{key}' has {value.shape[0]} entries for {n_systems} systems; "
                    "pass one value per system or a single shared value."
                )
            data[key] = value.repeat(n_systems)

    @staticmethod
    def _broadcast_cell(data: dict[str, Tensor], n_systems: int) -> None:
        """Expand one shared cell (and ``pbc``) to every system of a flat batch.

        Flattened batches look cells up per system (neighbor lists, coordinate
        wrapping, long-range Coulomb, stress). A single ``(3, 3)`` or
        ``(1, 3, 3)`` cell would otherwise reach only the first system, or be
        read as one box holding every atom. ``repeat`` keeps any caller
        autograd link, and the result matches passing ``(B, 3, 3)`` directly,
        including the per-system stress shape.
        """
        cell = data.get("cell")
        if cell is None or n_systems == 1 or (cell.ndim == 3 and cell.shape[0] != 1):
            return
        data["cell"] = cell.reshape(1, 3, 3).repeat(n_systems, 1, 1)
        pbc = data.get("pbc")
        if pbc is not None and pbc.ndim == 2 and pbc.shape[0] == 1:
            data["pbc"] = pbc.repeat(n_systems, 1)

    def _flattens_batch(self, n_atoms: int, *, periodic: bool, hessian: bool = False) -> bool:
        """Whether ``mol_flatten`` turns a rectangular ``(B, N, 3)`` batch into the flat mode-1 layout.

        Otherwise the batch stays dense (mode 0), which masks zero-number
        padding itself. Periodic batches always flatten, so the neighbor list
        carries image shifts.
        """
        return hessian or self.nb_threshold < n_atoms or torch.device(self.device).type == "cpu" or periodic

    @staticmethod
    def _read_mol_idx(data: dict[str, Tensor]) -> tuple[int, bool]:
        """Validate a flat ``mol_idx``; return the system count and whether the input has padding.

        Every tagged row counts, padding included, so a trailing system made
        only of padding keeps its place in the per-system inputs and outputs.
        Indices without any row are systems too, with zero energy. All checks
        share one host read, before anything is indexed by ``mol_idx``: an
        out-of-range index on CUDA is a device-side assertion that makes the
        process unusable.
        """
        numbers, mol_idx = data["numbers"], data["mol_idx"]
        if mol_idx.shape != numbers.shape or not mol_idx.numel():
            raise ValueError(
                f"mol_idx must contain one system index per atom; got shape {tuple(mol_idx.shape)} "
                f"for numbers of shape {tuple(numbers.shape)}."
            )
        pads = numbers.eq(0)
        lowest, highest = torch.aminmax(mol_idx)
        # Padding rows may carry any valid index, so only real atoms must ascend.
        so_far = torch.where(pads, 0, mol_idx).cummax(0).values
        ascending = (pads | (mol_idx >= so_far)).all()
        checks = torch.stack((lowest, highest, ascending.to(lowest.dtype), pads.any().to(lowest.dtype)))
        low, high, is_ascending, padded = checks.tolist()
        if low < 0:
            raise ValueError(f"mol_idx must contain nonnegative system indices; got {low}.")
        if not is_ascending:
            raise ValueError(
                "mol_idx must list the atoms system by system in ascending order, for example [0, 0, 0, 1, 1]; "
                "sort the atoms by system first."
            )
        return high + 1, bool(padded)

    @staticmethod
    def _check_periodic_counts(data: dict[str, Tensor], n_systems: int) -> None:
        """Raise when per-system ``cell`` or ``pbc`` rows do not match the systems, before any lookup by system.

        The count is the caller's, before systems made only of padding are
        dropped. Later the rows would be assigned to the wrong systems.
        """
        cell, pbc = data.get("cell"), data.get("pbc")
        if cell is None:  # pbc is ignored without a cell
            return
        if cell.ndim == 3 and cell.shape[0] not in (1, n_systems):
            raise ValueError(
                f"'cell' has {cell.shape[0]} entries for {n_systems} systems; "
                "cell must contain one matrix per system or a single shared one."
            )
        if pbc is not None and pbc.ndim == 2 and pbc.shape[0] not in (1, n_systems):
            raise ValueError(
                f"'pbc' has {pbc.shape[0]} rows for {n_systems} systems; "
                "pbc must contain one row per system or a single shared (3,) setting."
            )

    @staticmethod
    def _has_padding(data: dict[str, Tensor]) -> bool:
        """Whether any atom is zero-number padding.

        One host read, offset by ``pad_input`` no longer making one. Skipped
        when ``_prepare_input`` already found every atom real.
        """
        return "_inference_atoms_per_system" not in data and bool(data["numbers"].eq(0).any())

    def _pack_real_atoms(self, data: dict[str, Tensor], n_systems: int) -> None:
        """Reduce a zero-padded input to its real atoms, in place, and record how to undo it.

        The flat mode-1 layout reserves only its final row for padding, so any
        other padding atom would join neighbor lists and charge equilibration
        as a real one. Rows stay sorted by system. Systems without real atoms
        are left out, with their charge, multiplicity, cell and pbc, because
        the model sizes per-system sums from the atoms it receives; they come
        back as zeros. The caller has checked that every per-system input has
        ``n_systems`` entries or a single shared one.
        """
        numbers = data["numbers"]
        real = numbers.ne(0).flatten().nonzero().squeeze(-1)
        if numbers.ndim == 2:
            mol_idx = torch.div(real, numbers.shape[1], rounding_mode="floor")
        else:
            mol_idx = data["mol_idx"].index_select(0, real).to(torch.long)
        sizes = torch.zeros(n_systems, dtype=torch.long, device=real.device)
        sizes.scatter_add_(0, mol_idx, torch.ones_like(mol_idx))
        has_atoms = sizes > 0
        largest, all_occupied = torch.stack((sizes.max(), has_atoms.all())).tolist()
        pbc = data.get("pbc")
        if pbc is not None and pbc.ndim == 2 and pbc.shape[0] == 1:
            data["pbc"] = pbc[0]  # shared, however many systems remain
        occupied: Tensor | None = None
        if not all_occupied:
            occupied = has_atoms.nonzero().squeeze(-1)
            mol_idx = (has_atoms.cumsum(0) - 1).index_select(0, mol_idx)
            for key, batched_ndim in (("charge", 1), ("mult", 1), ("cell", 3), ("pbc", 2)):
                value = data.get(key)
                if value is not None and value.ndim == batched_ndim and value.shape[0] == n_systems:
                    data[key] = value.index_select(0, occupied)
        for key in self.atom_feature_keys:
            if key in data:
                value = data[key]
                data[key] = (value.flatten(0, 1) if numbers.ndim == 2 else value).index_select(0, real)
        # Without a primary nbmat the calculator builds every list itself. Drop
        # stray ones, which index the unpacked rows.
        for suffix in nbops.NBMAT_SUFFIXES:
            data.pop(f"nbmat{suffix}", None)
            data.pop(f"shifts{suffix}", None)
        data["mol_idx"] = mol_idx
        self._batch = None
        self._max_mol_size = int(largest)
        self._packed_layout = _PackedLayout(numbers.shape, real, n_systems, occupied)

    @property
    def _packed_empty(self) -> bool:
        """Whether the prepared input has no real atom at all."""
        layout = self._packed_layout
        return layout is not None and layout.real.numel() == 0

    def _zero_with_graph(self, data: dict[str, Tensor]) -> Tensor:
        """A scalar zero that depends on every input and parameter requiring gradients.

        Without real atoms the model does not run, yet callers may still
        differentiate the result, as the dense path allows. Sums over empty
        slices give exact zeros and zero gradients whatever the values are;
        padding coordinates may be ``nan``.
        """
        zero = data["coord"].new_zeros(())
        for tensor in (*data.values(), *self.model.parameters()):
            if isinstance(tensor, Tensor) and tensor.requires_grad:
                zero = zero + tensor.flatten()[:0].sum().to(zero)
        return zero

    def _empty_output(
        self, data: dict[str, Tensor], layout: _PackedLayout, *, forces: bool, stress: bool, hessian: bool
    ) -> dict[str, Tensor]:
        """Zero outputs for an input without real atoms, with the keys and dtypes of a real evaluation."""
        coord = data["coord"]
        if forces or hessian:
            coord.requires_grad_(True)  # as set_grad_tensors does
        link = self._zero_with_graph(data)
        out = {
            "charges": coord.new_zeros(layout.shape) + link,
            "energy": coord.new_zeros(layout.n_systems, dtype=torch.float64) + link,
        }
        if self.is_nse:
            out["spin_charges"] = coord.new_zeros(layout.shape) + link
        if not (hessian or self._train):
            link = link.detach()  # derivatives carry a graph only when create_graph is set
        if forces or hessian:
            out["forces"] = coord.new_zeros((*layout.shape, 3)) + link
        if stress:
            cell = data.get("cell")
            assert cell is not None, "Stress calculation requires cell"
            out["stress"] = cell.new_zeros((3, 3) if cell.ndim == 2 else (layout.n_systems, 3, 3)) + link
        if hessian:
            n_atoms = layout.shape.numel()
            out["hessian"] = coord.new_zeros((n_atoms, 3, n_atoms, 3))
        return self.keep_only(out)

    def mol_flatten(self, data: dict[str, Tensor], *, hessian: bool = False) -> dict[str, Tensor]:
        """Flatten the input data for multiple molecules.
        Will not flatten for batched input and molecule size below threshold.
        Zero-number padding is dropped from flattened input, unless the caller
        supplies ``nbmat``; ``mol_unflatten`` restores the caller's layout.
        """
        self._packed_layout = None
        builds_nbmat = data.get("nbmat") is None
        ndim = data["coord"].ndim
        explicit_mode2 = data.get("nbmat") is not None and data["nbmat"].ndim == 3
        if explicit_mode2:
            self._broadcast_per_system(data, data["coord"].shape[0])
            self._batch = None
            self._max_mol_size = data["coord"].shape[1]
            return data
        if ndim == 2:
            self._batch = None
            padded = False
            if "mol_idx" not in data:
                data["mol_idx"] = torch.zeros(data["coord"].shape[0], dtype=torch.long, device=self.device)
                self._max_mol_size = data["coord"].shape[0]
                n_systems = 1
                padded = builds_nbmat and self._has_padding(data)
            elif builds_nbmat:
                n_systems, padded = self._read_mol_idx(data)
                if n_systems == 1:
                    self._max_mol_size = len(data["mol_idx"])
                elif not padded:
                    self._max_mol_size = data["mol_idx"].unique(return_counts=True)[1].max().item()
            elif data["mol_idx"][-1] == 0:
                self._max_mol_size = len(data["mol_idx"])
                n_systems = 1
            else:
                self._max_mol_size = data["mol_idx"].unique(return_counts=True)[1].max().item()
                n_systems = int(data["mol_idx"].max().item()) + 1
            self._broadcast_per_system(data, n_systems)
            if builds_nbmat:
                self._check_periodic_counts(data, n_systems)
            self._broadcast_cell(data, n_systems)
            if padded:
                self._pack_real_atoms(data, n_systems)

        elif ndim == 3:
            B, N = data["coord"].shape[:2]
            self._broadcast_per_system(data, B)
            if hessian and B != 1:
                raise NotImplementedError("Hessian calculation is not supported for batched inputs with B > 1")
            self._max_mol_size = N
            if self._flattens_batch(N, periodic=data.get("cell") is not None, hessian=hessian):
                if builds_nbmat:
                    self._check_periodic_counts(data, B)
                self._broadcast_cell(data, B)
                if builds_nbmat and self._has_padding(data):
                    self._pack_real_atoms(data, B)
                    return data
                self._batch = B
                data["mol_idx"] = torch.repeat_interleave(
                    torch.arange(0, B, device=self.device), torch.full((B,), N, device=self.device)
                )
                for k, v in data.items():
                    if k in self.atom_feature_keys:
                        data[k] = v.flatten(0, 1)
            else:
                self._batch = None
        return data

    def mol_unflatten(self, data: dict[str, Tensor], batch=None) -> dict[str, Tensor]:
        layout = self._packed_layout
        if batch is None and layout is not None:
            n_real = layout.real.numel()
            for k, v in data.items():
                quantity = k.removesuffix("_std")  # keep_only also passes <output>_std
                if quantity in self.atom_feature_keys:
                    # unpad_output leaves the dummy row on per-atom _std outputs
                    data[k] = layout.expand_atoms(v[:n_real])
                elif quantity == "hessian":
                    data[k] = layout.expand_hessian(v)
                elif (
                    quantity in self.keys_out
                    and layout.occupied is not None
                    and v.ndim > 0  # a scalar output has no system axis
                    and len(v) == len(layout.occupied)
                ):
                    data[k] = layout.expand_systems(v)
            return data
        batch = batch if batch is not None else self._batch
        if batch is not None:
            for k, v in data.items():
                if k in self.atom_feature_keys:
                    data[k] = v.view(batch, -1, *v.shape[1:])
        return data

    def _reject_unsupported_periodic_lr(self, cell: Tensor | None, pbc: Any) -> None:
        """Reject active PBC when the calculator relies on an embedded all-pairs or unbounded LR list."""
        if cell is None:
            return
        unsupported_embedded_coulomb = getattr(self, "_has_embedded_simple_coulomb", False) or (
            getattr(self, "_has_embedded_dsf_coulomb", False)
            and self._coulomb_cutoff is not None
            and not math.isfinite(self._coulomb_cutoff)
        )
        unbounded_lr = getattr(self, "_lr_nblist_is_all_pairs", False) and self.external_coulomb is None
        if not (unsupported_embedded_coulomb or unbounded_lr):
            return
        if not bool(normalize_pbc(pbc, cell, self.device).any().item()):
            return
        raise ValueError(
            "Periodic boundary conditions are not supported for models with an embedded "
            "all-pairs LRCoulomb(method='simple') module or an infinite embedded long-range cutoff. "
            "Use an externalized periodic Coulomb method ('dsf', 'ewald', or 'pme'), "
            "embed LRCoulomb(method='ewald' | 'pme') for full 3D PBC, or disable pbc."
        )

    def make_nbmat(self, data: dict[str, Tensor], *, streaming_coulomb: bool = False) -> dict[str, Tensor]:
        if data.get("cell") is not None:
            AIMNet2Calculator._reject_unsupported_periodic_lr(self, data["cell"], data.get("pbc"))
        cell_batched, pbc, batch_idx = _build_short_range_nbmat(self, data)
        cell = data.get("cell")
        N = data["coord"].shape[0]
        # Canonical row order makes the downstream summation order repeatable.
        sort_rows = getattr(self, "_deterministic", False)

        # Only a validated first-order inference call can omit Coulomb's
        # all-pairs topology. D3 still owns that topology when it previously
        # shared the full list: its coordination numbers include those pairs
        # even beyond the dispersion-energy switching radius. Embedded or
        # unknown LR consumers must retain their normal preparation too.
        if (
            streaming_coulomb
            and cell is None
            and type(self.external_coulomb) is LRCoulomb
            and self.external_coulomb.method == "simple"
            and self.external_dftd3 is None
            and not self._detect_embedded_lr_modules()
            and not self._has_embedded_dispersion()
        ):
            return data

        # Per-call dense Coulomb neighbor list for Ewald / PME: estimate the
        # batch-max real-space cutoff from accuracy + system geometry, build a
        # one-shot AdaptiveNeighborList for that cutoff, and alias it into
        # both `nbmat_coulomb` and `nbmat_lr` so embedded modules that fall
        # back to the shared LR list continue to work.
        has_ewald_pme = (
            self.external_coulomb is not None or getattr(self, "_embedded_ewald_pme_accuracy", None) is not None
        )
        if has_ewald_pme and self._coulomb_method in ("ewald", "pme") and cell is not None:
            from nvalchemiops.torch.interactions.electrostatics import (
                estimate_ewald_parameters,
                estimate_pme_parameters,
            )

            if self.external_coulomb is not None:
                accuracy = float(getattr(self.external_coulomb, "ewald_accuracy", 1e-8))
            else:
                accuracy = float(self._embedded_ewald_pme_accuracy)  # type: ignore[arg-type]
            with torch.no_grad():
                if self._coulomb_method == "ewald":
                    params = estimate_ewald_parameters(
                        positions=data["coord"],
                        cell=cell_batched,
                        batch_idx=batch_idx,
                        accuracy=accuracy,
                    )
                else:
                    params = estimate_pme_parameters(
                        positions=data["coord"],
                        cell=cell_batched,
                        batch_idx=batch_idx,
                        accuracy=accuracy,
                    )
                rs_cut = float(params.real_space_cutoff.max().item())

            # Per-call neighbor list, sized once per eval (do not cache).
            nblist_coulomb = AdaptiveNeighborList(cutoff=rs_cut)
            nbmat_coulomb, _, shifts_coulomb = nblist_coulomb(
                positions=data["coord"],
                cell=cell_batched,
                pbc=pbc,
                batch_idx=batch_idx,
                fill_value=N,
            )
            nbmat_coulomb, shifts_coulomb = _add_padding_row(nbmat_coulomb, shifts_coulomb, N, sort=sort_rows)
            data["nbmat_coulomb"] = nbmat_coulomb
            data["nbmat_lr"] = nbmat_coulomb
            assert shifts_coulomb is not None
            data["shifts_coulomb"] = shifts_coulomb
            data["shifts_lr"] = shifts_coulomb

            # DFTD3 keeps its own neighbor list flow when present.
            if self._nblist_dftd3 is not None:
                nbmat_dftd3, _, shifts_dftd3 = self._nblist_dftd3(
                    positions=data["coord"],
                    cell=cell_batched,
                    pbc=pbc,
                    batch_idx=batch_idx,
                    fill_value=N,
                )
                nbmat_dftd3, shifts_dftd3 = _add_padding_row(nbmat_dftd3, shifts_dftd3, N, sort=sort_rows)
                data["nbmat_dftd3"] = nbmat_dftd3
                if shifts_dftd3 is not None:
                    data["shifts_dftd3"] = shifts_dftd3
                if self._embedded_ewald_pme_accuracy is not None and self._dftd3_cutoff > rs_cut:
                    data["nbmat_lr"] = nbmat_dftd3
                    if shifts_dftd3 is not None:
                        data["shifts_lr"] = shifts_dftd3
            elif self._nblist_lr is not None:
                # Shared LR path active for DFTD3 only (since coulomb_cutoff is None).
                nbmat_dftd3, _, shifts_dftd3 = self._nblist_lr(
                    positions=data["coord"],
                    cell=cell_batched,
                    pbc=pbc,
                    batch_idx=batch_idx,
                    fill_value=N,
                )
                nbmat_dftd3, shifts_dftd3 = _add_padding_row(nbmat_dftd3, shifts_dftd3, N, sort=sort_rows)
                data["nbmat_dftd3"] = nbmat_dftd3
                if shifts_dftd3 is not None:
                    data["shifts_dftd3"] = shifts_dftd3
                if self._embedded_ewald_pme_accuracy is not None and self._dftd3_cutoff > rs_cut:
                    data["nbmat_lr"] = nbmat_dftd3
                    if shifts_dftd3 is not None:
                        data["shifts_lr"] = shifts_dftd3
            return data

        # Unified neighbor list when LR module cutoffs are similar
        if self._nblist_lr is not None:
            if self._coulomb_cutoff == float("inf"):
                # Every atom pairs with its own molecule only, so the largest one bounds the row.
                self._nblist_lr.max_neighbors = N if cell is not None else self._max_mol_size
            nbmat_lr, _, shifts_lr = self._nblist_lr(
                positions=data["coord"],
                cell=cell_batched,
                pbc=pbc,
                batch_idx=batch_idx,
                fill_value=N,
            )
            nbmat_lr, shifts_lr = _add_padding_row(nbmat_lr, shifts_lr, N, sort=sort_rows)

            # All LR modules share the same neighbor list when cutoffs are similar
            data["nbmat_lr"] = nbmat_lr
            data["nbmat_coulomb"] = nbmat_lr
            data["nbmat_dftd3"] = nbmat_lr
            if cell is not None and shifts_lr is not None:
                data["shifts_lr"] = shifts_lr
                data["shifts_coulomb"] = shifts_lr
                data["shifts_dftd3"] = shifts_lr
        else:
            if self._nblist_coulomb is not None:
                if self._coulomb_cutoff == float("inf"):
                    self._nblist_coulomb.max_neighbors = N if cell is not None else self._max_mol_size
                nbmat_coulomb, _, shifts_coulomb = self._nblist_coulomb(
                    positions=data["coord"],
                    cell=cell_batched,
                    pbc=pbc,
                    batch_idx=batch_idx,
                    fill_value=N,
                )
                nbmat_coulomb, shifts_coulomb = _add_padding_row(nbmat_coulomb, shifts_coulomb, N, sort=sort_rows)
                data["nbmat_coulomb"] = nbmat_coulomb
                # Set nbmat_lr for backward compatibility with code expecting unified LR neighbor list
                data["nbmat_lr"] = nbmat_coulomb
                if cell is not None and shifts_coulomb is not None:
                    data["shifts_coulomb"] = shifts_coulomb
                    data["shifts_lr"] = shifts_coulomb

                if self._nblist_dftd3 is not None:
                    nbmat_dftd3, _, shifts_dftd3 = self._nblist_dftd3(
                        positions=data["coord"],
                        cell=cell_batched,
                        pbc=pbc,
                        batch_idx=batch_idx,
                        fill_value=N,
                    )
                    nbmat_dftd3, shifts_dftd3 = _add_padding_row(nbmat_dftd3, shifts_dftd3, N, sort=sort_rows)
                    data["nbmat_dftd3"] = nbmat_dftd3
                    if cell is not None and shifts_dftd3 is not None:
                        data["shifts_dftd3"] = shifts_dftd3

            elif self._nblist_dftd3 is not None:
                # DFTD3-only configuration: populate nbmat_lr for backward compatibility
                nbmat_dftd3, _, shifts_dftd3 = self._nblist_dftd3(
                    positions=data["coord"],
                    cell=cell_batched,
                    pbc=pbc,
                    batch_idx=batch_idx,
                    fill_value=N,
                )
                nbmat_dftd3, shifts_dftd3 = _add_padding_row(nbmat_dftd3, shifts_dftd3, N, sort=sort_rows)
                data["nbmat_dftd3"] = nbmat_dftd3
                data["nbmat_lr"] = nbmat_dftd3
                if cell is not None and shifts_dftd3 is not None:
                    data["shifts_dftd3"] = shifts_dftd3
                    data["shifts_lr"] = shifts_dftd3

        return data

    def pad_input(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        N = data["nbmat"].shape[0]
        mol_idx = data["mol_idx"]
        if mol_idx.shape[0] != N:
            # The dummy row joins the last system, without a host read of its index.
            assert mol_idx.shape[0] == N - 1, "Invalid shape"
            data["mol_idx"] = torch.cat((mol_idx, mol_idx[-1:]))
        for k in ("coord", "numbers"):
            if k in data:
                data[k] = maybe_pad_dim0(data[k], N)
        return data

    def unpad_output(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        N = data["nbmat"].shape[0] - 1
        for k, v in data.items():
            if k in self.atom_feature_keys:
                data[k] = maybe_unpad_dim0(v, N)
        return data

    def set_grad_tensors(self, data: dict[str, Tensor], forces=False, stress=False, hessian=False) -> dict[str, Tensor]:
        data, self._saved_for_grad, _ = derivatives.set_grad_tensors(
            data,
            forces=forces,
            stress=stress,
            hessian=hessian,
            dftd3_differentiable=getattr(self, "_embedded_tabulated_dftd3", False),
        )
        return data

    def keep_only(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        ret = {}
        for k, v in data.items():
            if k in self.keys_out or (k.endswith("_std") and k[:-4] in self.keys_out):
                ret[k] = v
        return ret

    def get_derivatives(
        self,
        data: dict[str, Tensor],
        forces: bool = False,
        stress: bool = False,
        hessian: bool = False,
        coulomb_terms: ExternalDerivativeTerms | None = None,
    ) -> dict[str, Tensor]:
        return derivatives.get_derivatives(
            data,
            forces=forces,
            stress=stress,
            hessian=hessian,
            coulomb_terms=coulomb_terms,
            saved_for_grad=self._saved_for_grad,
            # Use stored train mode for create_graph decision
            create_graph=hessian or self._train,
        )

    calculate_hessian = staticmethod(derivatives.calculate_hessian)

    @torch.inference_mode(False)
    @torch.enable_grad()
    def hessian_vector_product(
        self,
        data: dict[str, Any],
        vectors: Tensor,
        *,
        eps: float | None = None,
        validate_species: bool = True,
        create_graph: bool = False,
    ) -> Tensor:
        """Matrix-free Hessian-vector product(s) ``H @ v`` for one structure.

        Computes ``H @ v`` without forming the dense ``(N, 3, N, 3)`` Hessian,
        enabling Lanczos/LOBPCG negative-curvature checks and CG-Newton
        preconditioning on large systems.

        Parameters
        ----------
        data : dict
            Single-structure input (same keys as ``eval``); a singleton mode-2
            batch (``B == 1``) counts as one structure. Batched (``B > 1``) or
            multi-molecule ``mol_idx`` inputs are not supported.
        vectors : Tensor
            Direction(s), shape ``(N, 3)`` or ``(K, N, 3)``, one row per input
            atom. Rows of zero-number padding are ignored. A singleton mode-2
            batch takes its real atoms only.
        eps : float, optional
            Deprecated and unused since the PME energy-graph migration (every
            backend's product is exact reverse-mode autograd). Passing any
            value emits a ``DeprecationWarning``.
        create_graph : bool
            If ``True``, keep the HVP in the graph so it can compose with an
            outer loss. Default ``False`` preserves the numeric/detached
            operator-action behavior.

        Returns
        -------
        Tensor
            ``H @ v``, shape ``(N, 3)`` or ``(K, N, 3)``, matching ``vectors``,
            with zeros at padding atoms.

        Notes
        -----
        The product is an exact reverse-mode autograd computation for every
        backend, including external Coulomb and DFTD3 terms. It uses the
        original eager model, including when ``compile_model=True``, because
        higher derivatives require an autograd graph rather than the compiled
        inference forward. It mirrors the dense
        :meth:`calculate_hessian` assembly, so ``hessian_vector_product(v)``
        equals ``H.reshape(3N, 3N) @ v`` to the backend's tolerance. The
        default return is detached; set ``create_graph=True`` when the HVP
        must compose with an outer computation. See :meth:`calculate_hessian`
        for the detached-Hessian contract and the fully-differentiable recipe.

        Integration note: the external modules run via
        ``_run_external_modules(forces=False, hessian=(method == 'dsf'))`` --
        ENERGY-GRAPH mode so every external term (DFTD3 + Coulomb) stays
        differentiable w.r.t. ``coord`` and its curvature is captured by the
        autograd vjp. ``forces=False`` (not ``True``) is required: with
        ``forces=True`` the DFTD3 branch takes its detached explicit-force path
        and its second-derivative curvature is silently dropped from ``H @ v``.
        The ``hessian`` flag routes dsf through its differentiable closed-form
        torch path (``_coul_dsf_torch``); ewald/pme energies are always in the
        graph.

        Dtype / differentiability caveats:

        * Return dtype is the model dtype (typically float32) for ``simple`` and
          ``dsf``, and **float64** for ``ewald``/``pme`` (preserving the
          contract established when the periodic block was finite-difference).
        * With ``create_graph=False`` the returned product is detached numeric
          operator action. With ``create_graph=True`` the HVP remains
          differentiable w.r.t. graph-attached coordinates / model parameters;
          vectors are still treated as numeric directions.
        """
        if eps is not None:
            warnings.warn(
                "hessian_vector_product(eps=...) is unused since the PME energy-graph "
                "migration (all backends are exact reverse-mode autograd) and will be removed.",
                DeprecationWarning,
                stacklevel=2,
            )
        with cuda_work(getattr(self, "device", None)):
            self._validate_finite(data)
            # Same species/charge validation contract as `eval` (opt-out via
            # validate_species=False); otherwise unsupported elements / charged
            # systems would yield undefined output silently.
            if validate_species:
                self._validate_species_and_charge(data)
            # Warn once if the caller requests an open-shell `mult` this model ignores.
            self._maybe_warn_mult_ignored(data)
            coord_in = torch.as_tensor(data["coord"])
            if coord_in.ndim == 3 and coord_in.shape[0] > 1:
                raise NotImplementedError("hessian_vector_product supports a single structure only (got 3D batch).")
            if coord_in.ndim == 2 and data.get("mol_idx") is not None:
                mol_idx_t = torch.as_tensor(data["mol_idx"])
                if mol_idx_t.numel() and int(mol_idx_t.max()) > 0:
                    raise NotImplementedError(
                        "hessian_vector_product supports a single structure only (got mol_idx batch)."
                    )

            # prepare_input / set_grad_tensors mutate instance scratch state and can
            # persistently flip Coulomb method/cutoff/list-builder state via
            # prepare_input's simple->dsf PBC auto-switch. Snapshot now and restore
            # in the finally so a single HVP call leaves the calculator unmodified.
            # The per-vector loop reads self._saved_for_grad and self.external_coulomb,
            # so the result must be fully computed inside the try before state is
            # restored.
            eval_state = self._snapshot_eval_state()
            try:
                result = self._hessian_vector_product_impl(data, vectors, create_graph=create_graph)
            finally:
                self._restore_eval_state(eval_state)
                # _restore_eval_state already undid any PBC auto-switch from
                # prepare_input; drop the (now-redundant) pending restore marker.
                self._pbc_coulomb_restore = None
            return result

    @staticmethod
    def _check_hvp_vectors(vectors: Tensor, n_atoms: int) -> None:
        if vectors.shape[-2:] != (n_atoms, 3):
            raise ValueError(f"vectors must have trailing shape ({n_atoms}, 3); got {tuple(vectors.shape)}")

    def _hessian_vector_product_impl(self, data: dict[str, Any], vectors: Tensor, *, create_graph: bool) -> Tensor:
        """Core HVP computation; instance-state snapshot/restore is handled by
        :meth:`hessian_vector_product`. See that method for the contract."""
        # Deliberate parallel forward path: this mirrors `eval` +
        # `_run_external_modules` but builds an autograd-differentiable energy
        # WITHOUT the dense Hessian assembly. Keep it in sync if the main
        # forward path changes.
        prepared = self.prepare_input(data, hessian=True)
        layout = self._packed_layout
        if self._packed_empty:
            assert layout is not None
            vecs = torch.as_tensor(vectors, device=prepared["coord"].device)
            self._check_hvp_vectors(vecs, layout.shape.numel())
            periodic = self._coulomb_method in ("ewald", "pme")
            product = torch.zeros_like(vecs, dtype=torch.float64 if periodic else prepared["coord"].dtype)
            return product + self._zero_with_graph(prepared) if create_graph else product
        if "mol_idx" in prepared and prepared["mol_idx"][-1] > 0:
            raise NotImplementedError("hessian_vector_product supports a single structure only.")
        prepared = self.set_grad_tensors(prepared, forces=True, hessian=True)
        if isinstance(self.model, torch.jit.ScriptModule):
            with torch.jit.optimized_execution(False):  # type: ignore
                prepared = self.model(prepared)
        else:
            prepared = self.model(prepared)

        method = self._coulomb_method
        # Run the external modules in ENERGY-GRAPH mode (forces=False) so every
        # external contribution stays differentiable w.r.t. ``coord`` and its
        # second-derivative curvature is captured by the autograd vjp below. The
        # HVP does NOT use the explicit forces these modules can return -- it
        # recomputes ``forces_diff = -autograd.grad(E, coord)`` itself -- so we
        # only need the ENERGY in the graph, not the detached explicit-force path.
        #
        #   * DFTD3 (if attached -- the production default): with ``forces=False``
        #     and ``coord.requires_grad=True``, ``_run_external_modules`` takes its
        #     in-graph branch (``dftd3_energy_graph`` True), so the D3 energy is
        #     differentiable and its curvature enters ``H @ v``. This matches the
        #     dense path, which keeps D3 in-graph via ``hessian=True``. (With
        #     ``forces=True`` D3 would take its DETACHED explicit-force path and its
        #     curvature would be silently dropped from the product.)
        #   * dsf: ``hessian=True`` routes ``LRCoulomb.forward`` through its
        #     DIFFERENTIABLE closed-form torch path (``_coul_dsf_torch``), so the
        #     dsf curvature is in the autograd graph. dsf has no dense FD block, so
        #     ``hessian=True`` adds no wasteful work, and this guarantees correct
        #     routing regardless of how the (process-wide cached) model's embedded
        #     Coulomb method was last set by another caller.
        #   * ewald/pme/simple: their energies are always in the autograd graph
        #     (Ewald/PME are energy-graph-only since the nvalchemiops >=0.4.1
        #     migration), so the vjp below carries the FULL periodic curvature
        #     including the charge-response d^2E/(dq.dr); no FD supplement
        #     exists or is needed. The Coulomb branch returns just ``data`` (no
        #     terms) for forces=False, but ``_run_external_modules`` always
        #     returns the ``(data, terms)`` 2-tuple, so the unpacking below is
        #     safe.
        # The autograd vjp therefore captures NN + short-range + DFTD3 + the
        # full Coulomb curvature, matching the dense assembly term-by-term.
        external_hessian = method == "dsf"
        prepared, _coulomb_terms = self._run_external_modules(
            prepared, forces=False, stress=False, hessian=external_hessian
        )

        coord = self._saved_for_grad["coord"]
        coord_flat = coord.reshape(-1, 3)
        real_indices = (~prepared["mask_i"].reshape(-1)).nonzero(as_tuple=False).flatten()
        n_real = real_indices.numel()
        tot_energy = prepared["energy"].sum()
        # Every external LR energy (DSF torch path, Ewald/PME energy-graph) is
        # differentiable w.r.t. coord here, so this vjp carries the full
        # curvature of the total energy.
        forces_diff = -torch.autograd.grad(tot_energy, coord, create_graph=True)[0]

        device = coord.device
        vecs = torch.as_tensor(vectors, device=device)
        single = vecs.ndim == 2
        if single:
            vecs = vecs.unsqueeze(0)
        self._check_hvp_vectors(vecs, n_real if layout is None else layout.shape.numel())
        if layout is not None:
            vecs = vecs.index_select(-2, layout.real)

        outs = []
        for k in range(vecs.shape[0]):
            v = vecs[k].to(forces_diff.dtype)
            v_full = torch.zeros_like(coord_flat).index_copy(0, real_indices, v).reshape_as(coord)
            # autograd Hv = -d(forces . v)/dcoord = d^2E/dr^2 . v
            # (NN + short-range + dsf/simple/ewald/pme Coulomb + dftd3)
            hv_full = -torch.autograd.grad(
                forces_diff.flatten(),
                coord,
                grad_outputs=v_full.flatten(),
                retain_graph=True,
                create_graph=create_graph,
                allow_unused=True,
            )[0]
            hv = hv_full.reshape(-1, 3).index_select(0, real_indices)
            if method in ("ewald", "pme"):
                # Ewald/PME energies are in the autograd graph, so the vjp
                # above captures the full periodic curvature. Preserve the
                # documented float64 return contract for periodic systems
                # (established by the former FD block).
                hv = hv.to(torch.float64)
            if layout is not None:
                hv = hv.new_zeros((layout.shape.numel(), 3)).index_copy(0, layout.real, hv)
            outs.append(hv)
        result = torch.stack(outs, 0)
        return result[0] if single else result


# The methods that make or see the prepared data of an evaluation. Blocks of atoms replace neighbor matrices and
# distances there, so a calculator with another implementation of one of them keeps the other kernels.
_EVALUATION_STEPS = {
    name: vars(AIMNet2Calculator)[name]
    for name in (
        "prepare_input",
        "make_nbmat",
        "pad_input",
        "set_grad_tensors",
        "get_derivatives",
        "process_output",
        "unpad_output",
        "mol_unflatten",
        "keep_only",
    )
}
