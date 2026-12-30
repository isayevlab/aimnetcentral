from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor

NBMAT_SUFFIXES = ("", "_lr", "_coulomb", "_dftd3")
_SIGNED_INTEGER_DTYPES = {torch.int8, torch.int16, torch.int32, torch.int64}
_symbolic_trace = ContextVar("aimnet_symbolic_trace", default=False)


@contextmanager
def _symbolic_trace_context():
    token = _symbolic_trace.set(True)
    try:
        yield
    finally:
        _symbolic_trace.reset(token)


def _is_compiling() -> bool:
    return torch.compiler.is_compiling() or _symbolic_trace.get()


def _mode2_check(condition: Tensor, message: str) -> None:
    """Assert a data-dependent mode-2 invariant.

    Eager CPU raises ``ValueError`` from a host-side read.  CUDA and any
    ``torch.compile`` trace queue ``torch._assert_async`` instead, which never
    synchronizes, traces without a graph break, and raises ``RuntimeError``
    when it fires (on CUDA as a device-side assertion that poisons the
    context, so restart the process after a validation failure there).
    """
    if condition.device.type == "cuda" or _is_compiling():
        torch._assert_async(condition, message)
    elif not condition.item():
        raise ValueError(message)


def normalize_mode2_periodic_geometry(data: dict[str, Tensor], *, B: int) -> dict[str, Tensor]:
    """Normalize full-3D periodic mode-2 geometry in place."""
    cell = data.get("cell")
    pbc = data.get("pbc")
    shift_keys = [f"shifts{suffix}" for suffix in NBMAT_SUFFIXES]
    has_shifts = any(data.get(key) is not None for key in shift_keys)
    if cell is None:
        if pbc is not None:
            raise ValueError("pbc requires cell for mode-2 input.")
        if has_shifts:
            raise ValueError("shifts require cell for mode-2 input.")
        return data

    if not isinstance(cell, Tensor):
        cell = torch.as_tensor(cell)
    # A single cell shared by the batch is broadcast to every system, the
    # same way a (3,) pbc is below; the batched kernels index cell[system].
    if cell.ndim == 2 and cell.shape == (3, 3):
        cell = cell.unsqueeze(0)
    if cell.ndim != 3 or cell.shape[-2:] != (3, 3) or cell.shape[0] not in (1, B):
        raise ValueError(f"cell must have shape (3, 3), (1, 3, 3), or (B, 3, 3) with B={B}.")
    if cell.shape[0] == 1 and B > 1:
        cell = cell.expand(B, -1, -1)
    # A singular cell has no reciprocal lattice: the Ewald structure factor
    # returns nan and the per-system stress divides by det(cell). Filling a
    # padded-out slot with zeros is the common way to hit this, so reject it
    # here rather than let it surface as nan in one row of the output.
    _mode2_check(
        (torch.linalg.det(cell).abs() > 0).all(),
        "cell must be non-singular for every mode-2 system; copy a real cell into padded slots.",
    )
    data["cell"] = cell

    if pbc is None:
        pbc = torch.ones((B, 3), dtype=torch.bool, device=cell.device)
    else:
        pbc = torch.as_tensor(pbc, dtype=torch.bool, device=cell.device)
        if pbc.ndim == 1 and pbc.shape == (3,):
            pbc = pbc.unsqueeze(0).expand(B, -1)
        elif pbc.ndim != 2 or pbc.shape != (B, 3):
            raise ValueError("pbc must have shape (3,) or (B, 3).")
    _mode2_check(pbc.all(), "mode-2 periodic input requires full-3D pbc.")
    data["pbc"] = pbc
    return data


def validate_neighbor_suffix_layout(data: dict[str, Tensor]) -> None:
    """Require every supplied neighbor suffix to match the primary representation."""
    primary = data.get("nbmat")
    present = [
        (suffix, data.get(f"nbmat{suffix}"), data.get(f"shifts{suffix}"))
        for suffix in NBMAT_SUFFIXES
        if data.get(f"nbmat{suffix}") is not None or data.get(f"shifts{suffix}") is not None
    ]
    if not present:
        return
    if not isinstance(primary, Tensor):
        for suffix, neighbor, _shifts in present:
            if neighbor is None:
                raise ValueError(f"shifts{suffix} requires matching nbmat{suffix}.")
            if neighbor.ndim == 3:
                raise ValueError("3D suffixed neighbor matrices require a primary nbmat.")
        return
    if primary.ndim not in (2, 3):
        raise ValueError("nbmat must be 2D or 3D when suffixed neighbor matrices are supplied.")
    prefix = primary.shape[:2] if primary.ndim == 3 else primary.shape[:1]
    for suffix, neighbor, shifts in present:
        key = f"nbmat{suffix}"
        if neighbor is None:
            raise ValueError(f"{f'shifts{suffix}'} requires matching {key}.")
        if not isinstance(neighbor, Tensor) or neighbor.ndim != primary.ndim or neighbor.shape[: len(prefix)] != prefix:
            raise ValueError(f"{key} must match nbmat rank and leading shape {prefix}.")
        if shifts is not None and not isinstance(shifts, Tensor):
            raise ValueError(f"shifts{suffix} must be a tensor.")


def _validate_mode2_view_layout(value: Tensor, name: str) -> None:
    """Require flattening the batch and atom dimensions to be a view."""
    if value.ndim >= 2 and value.shape[0] and value.shape[1] and value.stride(0) != value.stride(1) * value.shape[1]:
        raise ValueError(f"{name} must be flattenable across (B, N) without a copy.")


def validate_mode2_nbmat_raw(data: dict[str, Tensor], *, suffix: str) -> None:
    """Validate one raw mode-2 neighbor matrix before dtype narrowing."""
    nbmat_key = f"nbmat{suffix}"
    shifts_key = f"shifts{suffix}"
    nbmat = data.get(nbmat_key)
    shifts = data.get(shifts_key)
    if nbmat is None:
        if shifts is not None:
            raise ValueError(f"{shifts_key} requires matching {nbmat_key}.")
        raise ValueError(f"{nbmat_key} is required for mode-2 validation.")
    if not isinstance(nbmat, Tensor):
        raise ValueError(f"{nbmat_key} must be a tensor.")  # noqa: TRY004
    if nbmat.ndim != 3:
        raise ValueError(f"{nbmat_key} must have shape (B, N, M).")
    if nbmat.dtype not in _SIGNED_INTEGER_DTYPES:
        raise ValueError(f"{nbmat_key} must use a signed integer dtype.")

    coord = data.get("coord")
    numbers = data.get("numbers")
    if not isinstance(coord, Tensor) or not isinstance(numbers, Tensor):
        raise ValueError("coord and numbers are required for mode-2 validation.")  # noqa: TRY004
    B, N, _M = nbmat.shape
    if coord.shape[:2] != (B, N) or numbers.shape != (B, N):
        raise ValueError(f"{nbmat_key} must match coord and numbers shape prefix (B, N).")
    for name, value in (("coord", coord), ("numbers", numbers), (nbmat_key, nbmat)):
        _validate_mode2_view_layout(value, name)
        if value.device != nbmat.device:
            raise ValueError(f"{name} and {nbmat_key} must be on the same device.")

    total_atoms = B * N
    if total_atoms > torch.iinfo(torch.int32).max:
        raise ValueError(f"{nbmat_key} B*N must fit in int32.")

    cell = data.get("cell")
    pbc = data.get("pbc")
    if cell is None:
        if pbc is not None:
            raise ValueError("pbc requires cell for mode-2 input.")
        if shifts is not None:
            raise ValueError(f"{shifts_key} requires cell for mode-2 input.")
    else:
        if not isinstance(cell, Tensor) or cell.device != nbmat.device:
            raise ValueError("cell and mode-2 neighbor tensors must be on the same device.")
        if cell.ndim != 3 or cell.shape != (B, 3, 3):
            raise ValueError("cell must be normalized to shape (B, 3, 3).")
        if pbc is None:
            raise ValueError("pbc must be normalized when cell is present.")
        if pbc.device != nbmat.device or pbc.shape != (B, 3):
            raise ValueError("pbc must be normalized to shape (B, 3).")
        _mode2_check(pbc.all(), "mode-2 periodic input requires full-3D pbc.")
        if shifts is None:
            raise ValueError(f"{shifts_key} is required when cell is present.")
        if shifts.shape != (*nbmat.shape, 3):
            raise ValueError(f"{shifts_key} must match {nbmat_key} shape plus a final dimension of 3.")
        if shifts.device != nbmat.device:
            raise ValueError(f"{shifts_key} and {nbmat_key} must be on the same device.")
        _validate_mode2_view_layout(shifts, shifts_key)
        if (
            shifts.dtype == torch.bool
            or shifts.dtype.is_complex
            or not (shifts.dtype in _SIGNED_INTEGER_DTYPES or shifts.dtype.is_floating_point)
        ):
            raise ValueError(f"{shifts_key} must be an integer or floating-point tensor.")
        if shifts.dtype.is_floating_point:
            _mode2_check(torch.isfinite(shifts).all(), f"{shifts_key} must be finite.")
            _mode2_check((shifts == shifts.round()).all(), f"{shifts_key} must be integral-valued.")
        # int8/int16/int32 values fit in int32 by construction, and the range
        # check is not merely redundant for them: 2**31 overflows those dtypes,
        # so torch wraps the Python scalar to -2**31 and `shifts < 2**31` is
        # False for every element, rejecting valid input.
        if shifts.dtype is torch.int64 or shifts.dtype.is_floating_point:
            _mode2_check(
                ((shifts >= -(2**31)) & (shifts < 2**31)).all(),
                f"{shifts_key} values must fit in int32.",
            )

    sentinel = total_atoms
    is_sentinel = nbmat == sentinel
    _mode2_check(
        ((nbmat >= 0) & (nbmat <= sentinel)).all(),
        f"{nbmat_key} contains an index outside [0, B*N].",
    )
    starts = torch.arange(B, device=nbmat.device, dtype=nbmat.dtype).view(B, 1, 1) * N
    in_batch = is_sentinel | ((nbmat >= starts) & (nbmat < starts + N))
    _mode2_check(in_batch.all(), f"{nbmat_key} contains an index outside its batch interval.")

    mask_i = numbers == 0
    _mode2_check(mask_i[..., -1].all(), "numbers must reserve the final atom as the final dummy.")
    previous_mask_i = torch.cat((torch.zeros_like(mask_i[..., :1]), mask_i), dim=-1)[..., :-1]
    _mode2_check(
        ~(previous_mask_i & ~mask_i).any(),
        "numbers padding must be a contiguous tail.",
    )
    safe_idx = nbmat.clamp(0, sentinel - 1)
    padded_neighbor = numbers.flatten().index_select(0, safe_idx.flatten()).view_as(nbmat) == 0
    excluded = is_sentinel | padded_neighbor
    previous_excluded = torch.cat((torch.zeros_like(excluded[..., :1]), excluded), dim=-1)[..., :-1]
    _mode2_check(
        ~(previous_excluded & ~excluded).any(),
        f"{nbmat_key} must have a packed sentinel/padded-neighbor tail.",
    )
    _mode2_check(
        ~(mask_i.unsqueeze(-1) & ~is_sentinel).any(),
        f"{nbmat_key} padded center rows must contain only the sentinel.",
    )
    if shifts is not None:
        center_slots = mask_i.unsqueeze(-1).unsqueeze(-1).expand_as(shifts)
        neighbor_slots = excluded.unsqueeze(-1).expand_as(shifts) & ~center_slots
        _mode2_check(
            (shifts.eq(0) | ~neighbor_slots).all(),
            f"{shifts_key} must be zero for sentinel and padded-neighbor slots.",
        )
        _mode2_check(
            (shifts.eq(0) | ~center_slots).all(),
            f"{shifts_key} must be zero for padded center rows.",
        )


_MODE2_VALIDATED_KEY = "_mode2_validated"


def mark_mode2_validated(data: dict[str, Tensor]) -> None:
    """Record on a freshly converted mode-2 batch that it has been validated.

    Only the calculator calls this, on the dict it built itself in
    ``to_input_tensors``; the model's ``prepare_input`` consumes the mark once
    and validates when it is absent.  The mark is a private key that
    ``to_input_tensors`` never forwards, so a caller's dict is never marked
    and a recursive evaluation re-validates its own, re-indexed input.
    """
    nbmat = data.get("nbmat")
    if isinstance(nbmat, Tensor) and nbmat.ndim == 3:
        # A CPU scalar, like ``_nb_mode``: the value is never read on device,
        # so no fill kernel is launched per evaluation.
        data[_MODE2_VALIDATED_KEY] = torch.ones((), dtype=torch.bool)


def consume_mode2_validated(data: dict[str, Tensor]) -> bool:
    """Remove the validation mark and report whether it was present.

    The mark is consumed, not read, so it never survives into a model output:
    a dict that is fed back to a standalone model is validated again.
    """
    return data.pop(_MODE2_VALIDATED_KEY, None) is not None


def validate_mode2_input(data: dict[str, Tensor]) -> None:
    """Validate a batch before any neighbor tensor is narrowed or consumed.

    Every entry path (the calculator, a standalone model, the calculator's
    Hessian split) calls this single chokepoint.  For flat inputs it only
    checks that suffixed neighbor matrices match the primary layout.  For a
    3D ``nbmat`` it normalizes the periodic geometry in place (a shared cell
    or ``pbc`` is broadcast to every system), requires finite coordinates,
    and validates every distinct neighbor matrix: suffixes that alias the
    same tensor object, with aliased or absent shifts, are validated once.
    It never marks ``data``; see :func:`mark_mode2_validated`.
    """
    nbmat = data.get("nbmat")
    validate_neighbor_suffix_layout(data)
    if not (isinstance(nbmat, Tensor) and nbmat.ndim == 3):
        return
    normalize_mode2_periodic_geometry(data, B=nbmat.shape[0])
    coord = data.get("coord")
    if isinstance(coord, Tensor) and coord.is_floating_point():
        # Dummy rows reach the periodic kernels with zero charge; a non-finite
        # coordinate there still poisons the Ewald structure factor.
        _mode2_check(torch.isfinite(coord).all(), "coord must be finite for mode-2 input.")
    seen: list[tuple[Tensor, Tensor | None]] = []
    for suffix in NBMAT_SUFFIXES:
        if f"nbmat{suffix}" not in data and f"shifts{suffix}" not in data:
            continue
        current = data.get(f"nbmat{suffix}")
        shifts = data.get(f"shifts{suffix}")
        if isinstance(current, Tensor) and any(
            current is previous and shifts is previous_shifts for previous, previous_shifts in seen
        ):
            continue
        validate_mode2_nbmat_raw(data, suffix=suffix)
        if isinstance(current, Tensor):
            seen.append((current, shifts))


def _prepare_mode2_neighbor_tensors(data: dict[str, Tensor]) -> None:
    """Create mode-2 masks and safe gather indices from validated int32 inputs."""
    nbmat = data["nbmat"]
    B, N, _M = nbmat.shape
    sentinel = B * N
    # Identity dedup is eager-only for the same reason as in `calc_masks`
    # below: a Python-level identity test would bake a wrong guard into a
    # traced graph.
    dedup = not _is_compiling()
    previous: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    mask_i = data["mask_i"]
    for suffix in NBMAT_SUFFIXES:
        key = f"nbmat{suffix}"
        if key not in data:
            continue
        current = data[key]
        reused = False
        if dedup:
            for source, mask_ij, gather, kernel in previous:
                if current is source:
                    data[f"mask_ij{suffix}"] = mask_ij
                    data[f"_nbmat_gather{suffix}"] = gather
                    data[f"_nbmat_kernel{suffix}"] = kernel
                    reused = True
                    break
        if reused:
            continue
        is_sentinel = current == sentinel
        safe_idx = torch.where(is_sentinel, torch.zeros_like(current), current)
        padded_neighbor = mask_i.flatten().index_select(0, safe_idx.flatten()).view_as(current)
        center_pad = mask_i.unsqueeze(-1)
        mask_ij = center_pad | is_sentinel | padded_neighbor
        gather = safe_idx.masked_fill(mask_ij, 0)
        kernel = current.masked_fill(mask_ij, sentinel)
        data[f"mask_ij{suffix}"] = mask_ij
        data[f"_nbmat_gather{suffix}"] = gather
        data[f"_nbmat_kernel{suffix}"] = kernel
        if dedup:
            previous.append((current, mask_ij, gather, kernel))


def convert_mode2_local_to_global(nbmat_local: Tensor, *, padding_mask: Tensor) -> Tensor:
    """Convert a legacy local matrix to packed global int32 indices.

    ``nbmat_local`` and ``padding_mask`` must be ``(B, N, M)`` tensors on the
    same device. The matrix must use a signed integer dtype, the mask must be
    boolean, exclusions must form a tail in every row, and the final center
    row must be fully excluded because ``N - 1`` is the required dummy atom.
    Unmasked values are local indices in ``[0, N - 1)``. The returned tensor
    is a new contiguous int32 matrix whose masked entries are the global
    sentinel ``B * N``. This helper does not reorder neighbors or shifts;
    producers owning aligned shifts must repack interleaved exclusions.

    See ``docs/calculator.md#batched-sparse-neighbor-matrices-mode-2`` for the
    complete public mode-2 contract and migration guidance.
    """
    if nbmat_local.ndim != 3 or padding_mask.shape != nbmat_local.shape:
        raise ValueError("nbmat_local and padding_mask must have identical shape (B, N, M).")
    if nbmat_local.device != padding_mask.device:
        raise ValueError("nbmat_local and padding_mask must be on the same device.")
    if nbmat_local.dtype not in _SIGNED_INTEGER_DTYPES:
        raise ValueError("nbmat_local must use a signed integer dtype.")
    if padding_mask.dtype != torch.bool:
        raise ValueError("padding_mask must be boolean.")
    B, N, _M = nbmat_local.shape
    sentinel = B * N
    if sentinel > torch.iinfo(torch.int32).max:
        raise ValueError("B*N must fit in int32.")
    _mode2_check(
        ~((padding_mask[..., :-1]) & ~padding_mask[..., 1:]).any(),
        "padding_mask must be tail-packed.",
    )
    _mode2_check(
        padding_mask[:, -1, :].all(),
        "padding_mask must exclude the final dummy center row.",
    )
    _mode2_check(
        (~padding_mask & ((nbmat_local < 0) | (nbmat_local >= N - 1))).logical_not().all(),
        "unmasked local indices are outside the local index range [0, N-1).",
    )
    local_int32 = nbmat_local.to(torch.int32)
    offsets = torch.arange(B, device=nbmat_local.device, dtype=torch.int32).view(B, 1, 1) * N
    result = torch.where(padding_mask, torch.full_like(local_int32, sentinel), local_int32 + offsets)
    return result.contiguous()


def set_nb_mode(data: dict[str, Tensor]) -> dict[str, Tensor]:
    """Logic to guess and set the neighbor model."""
    if "nbmat" in data:
        if data["nbmat"].ndim == 2:
            data["_nb_mode"] = torch.tensor(1)
        elif data["nbmat"].ndim == 3:
            data["_nb_mode"] = torch.tensor(2)
        else:
            raise ValueError(f"Invalid neighbor matrix shape: {data['nbmat'].shape}")
    else:
        data["_nb_mode"] = torch.tensor(0)
    return data


def infer_nb_mode(data: dict[str, Tensor]) -> int:
    """Derive the neighbor mode from tensor metadata alone.

    This is the definition `set_nb_mode` writes into `_nb_mode`, factored out
    so it can be evaluated without reading a tensor value. Ranks are static
    metadata, so this costs nothing and -- unlike `Tensor.item()` -- does not
    force a graph break under `torch.compile`.

    The `numbers` fallback covers data dicts assembled by hand for the packed
    layout without a neighbor matrix (`mol_sum` only needs `mol_idx`): packed
    inputs carry a flat 1D `numbers`, dense ones carry (B, N).
    """
    if "nbmat" in data:
        ndim = data["nbmat"].ndim
        if ndim == 2:
            return 1
        if ndim == 3:
            return 2
        raise ValueError("Invalid neighbor matrix shape")
    if "numbers" in data and data["numbers"].ndim == 1:
        return 1
    return 0


def get_nb_mode(data: dict[str, Tensor]) -> int:
    """Get the neighbor model.

    Eager reads the `_nb_mode` tensor, which is the serialized contract and
    stays the single source of truth there. Under `torch.compile` the same
    value is recovered from tensor metadata instead: `Tensor.item()` is a
    graph break, and this function is called ~27 times per forward, which on
    its own accounted for most of the breaks in a compiled AIMNet2 forward.

    The two agree by construction for anything that went through
    `set_nb_mode`, which every model forward calls in `prepare_input` before
    any consumer runs.
    """
    if _is_compiling():
        return infer_nb_mode(data)
    return int(data["_nb_mode"].item())


def calc_masks(data: dict[str, Tensor]) -> dict[str, Tensor]:
    """Calculate neighbor masks"""
    nb_mode = get_nb_mode(data)
    if nb_mode == 0:
        data["mask_i"] = data["numbers"] == 0
        data["mask_ij"] = torch.eye(
            data["numbers"].shape[1], device=data["numbers"].device, dtype=torch.bool
        ).unsqueeze(0)
        if _is_compiling():
            data["_input_padded"] = data["mask_i"].any()
            data["_natom"] = data["mask_i"].logical_not().sum(-1)
            data["mol_sizes"] = data["mask_i"].logical_not().sum(-1)
            data["mask_ij"] = data["mask_ij"] | (data["mask_i"].unsqueeze(-2) | data["mask_i"].unsqueeze(-1))
        elif data["mask_i"].any():
            data["_input_padded"] = torch.tensor(True)
            data["_natom"] = data["mask_i"].logical_not().sum(-1)
            data["mol_sizes"] = (~data["mask_i"]).sum(-1)
            data["mask_ij"] = data["mask_ij"] | (data["mask_i"].unsqueeze(-2) + data["mask_i"].unsqueeze(-1))
        else:
            data["_input_padded"] = torch.tensor(False)
            data["_natom"] = torch.tensor(data["numbers"].shape[1], device=data["numbers"].device)
            data["mol_sizes"] = torch.tensor(data["numbers"].shape[1], device=data["numbers"].device)
        data["mask_ij_lr"] = data["mask_ij"]
    elif nb_mode == 1:
        # padding must be the last atom
        data["mask_i"] = torch.arange(data["numbers"].shape[0], device=data["numbers"].device).eq(
            data["numbers"].shape[0] - 1
        )
        # Track processed arrays by their data pointer to avoid redundant mask
        # calculations. `Tensor.data_ptr()` is not traceable: under
        # torch.compile the resulting dict key is unhashable, and dynamo
        # responds by skipping the whole enclosing frame rather than breaking
        # the graph. Recomputing these masks -- one elementwise compare each --
        # is much cheaper than losing the compiled forward, so the dedup is
        # eager-only.
        dedup = not _is_compiling()
        processed: dict[int, str] = {}  # data_ptr -> mask_suffix
        for suffix in ("", "_lr", "_coulomb", "_dftd3"):
            nbmat_key = f"nbmat{suffix}"
            if nbmat_key in data:
                if dedup:
                    ptr = data[nbmat_key].data_ptr()
                    if ptr in processed:
                        data[f"mask_ij{suffix}"] = data[f"mask_ij{processed[ptr]}"]
                        continue
                    processed[ptr] = suffix
                data[f"mask_ij{suffix}"] = data[nbmat_key] == data["numbers"].shape[0] - 1
        data["_input_padded"] = torch.tensor(True)
        mol_idx = data["mol_idx"]
        real_idx = mol_idx[:-1].to(torch.long)
        if _is_compiling() and "charge" in data:
            # ``charge`` has one entry per molecule, so its length is static
            # shape metadata: no device sync and no unbacked symbol. The
            # calculator broadcasts a shared scalar charge to this length
            # before the compiled forward.
            n_mol = data["charge"].shape[0]
        else:
            # Count molecules from mol_idx, ignoring the trailing dummy, so a
            # scalar charge shared by several molecules keeps working. This
            # costs one host sync, no more than torch.bincount (which reads
            # the max on the host to size its output). charge.shape[0] would
            # avoid the sync but is wrong for a shared scalar charge.
            n_mol = int(real_idx.max().item()) + 1 if real_idx.numel() > 0 else 1
        # The dummy may carry its own bucket index (mol_idx[-1] == n_mol).
        # Fold it into the last molecule so eager and compiled reductions
        # agree; build a new tensor so the caller's mol_idx is untouched.
        data["mol_idx"] = torch.cat((mol_idx[:-1], mol_idx[-1:].clamp(max=n_mol - 1)))
        mol_sizes = torch.zeros(n_mol, device=mol_idx.device, dtype=torch.long)
        mol_sizes.scatter_add_(0, real_idx, torch.ones_like(real_idx))
        data["mol_sizes"] = mol_sizes
        # Cache the molecule count as a CPU tensor for eager mol_sum. Compiled
        # mol_sum derives it from the charge input instead of this cache.
        if not _is_compiling():
            data["_num_mol"] = torch.tensor(n_mol)
        data["_natom"] = data["mol_sizes"]
    elif nb_mode == 2:
        data["mask_i"] = data["numbers"] == 0
        _prepare_mode2_neighbor_tensors(data)
        data["_input_padded"] = torch.tensor(True)
        data["mol_sizes"] = (~data["mask_i"]).sum(-1)
        data["_natom"] = data["mol_sizes"]
    else:
        raise ValueError(f"Invalid neighbor mode: {nb_mode}")

    return data


def mask_ij_(
    x: Tensor,
    data: dict[str, Tensor],
    mask_value: float = 0.0,
    inplace: bool = True,
    suffix: str = "",
) -> Tensor:
    mask = data[f"mask_ij{suffix}"]
    for _i in range(x.ndim - mask.ndim):
        mask = mask.unsqueeze(-1)
    if inplace:
        x.masked_fill_(mask, mask_value)
    else:
        x = x.masked_fill(mask, mask_value)
    return x


def is_input_padded(data: dict[str, Tensor]) -> bool:
    """Whether the input carries padding atoms that must be masked out.

    Packed (mode 1) and batched-neighbor (mode 2) layouts always reserve
    padding, so the answer is structural. Only the dense mode-0 layout makes
    it depend on the data, and reading that bool costs a `Tensor.item()`.

    Under `torch.compile` that read is a graph break, so this reports True
    unconditionally instead. That is exact for modes 1 and 2, and for mode 0
    it only means the mask is applied when it happens to be all-false --
    `masked_fill` with an all-false mask is the identity, on values and on
    gradients alike, so the result is unchanged either way.
    """
    if _is_compiling():
        return True
    return bool(data["_input_padded"].item())


def mask_i_(x: Tensor, data: dict[str, Tensor], mask_value: float = 0.0, inplace: bool = True) -> Tensor:
    nb_mode = get_nb_mode(data)
    if nb_mode == 0:
        if is_input_padded(data):
            mask = data["mask_i"]
            for _i in range(x.ndim - mask.ndim):
                mask = mask.unsqueeze(-1)
            if inplace:
                x.masked_fill_(mask, mask_value)
            else:
                x = x.masked_fill(mask, mask_value)
    elif nb_mode == 1:
        if _is_compiling():
            return torch.cat([x[:-1], torch.full_like(x[:1], mask_value)], dim=0)
        if inplace:
            # Slice fill avoids a CPU scalar tensor copy during CUDA capture.
            x[-1:].fill_(mask_value)
        else:
            x = torch.cat([x[:-1], torch.zeros_like(x[:1])], dim=0)
    elif nb_mode == 2:
        mask = data["mask_i"]
        for _i in range(x.ndim - mask.ndim):
            mask = mask.unsqueeze(-1)
        if inplace:
            x.masked_fill_(mask, mask_value)
        else:
            x = x.masked_fill(mask, mask_value)
    else:
        raise ValueError(f"Invalid neighbor mode: {nb_mode}")
    return x


def resolve_suffix(data: dict[str, Tensor], suffixes: list[str]) -> str:
    """Try suffixes in order, return first found, raise if none exist.

    This function makes fallback behavior explicit by requiring a list
    of acceptable suffixes. Each module controls which neighbor lists
    are acceptable for its operations.

    For nb_mode=0 (no neighbor matrix), returns empty string since
    neighbor lists are not used in that mode.

    Parameters
    ----------
    data : dict
        Data dictionary containing neighbor matrices.
    suffixes : list[str]
        List of suffixes to try in priority order (e.g., ["_dftd3", "_lr"]).
        Empty string "" can be included for fallback to base nbmat.

    Returns
    -------
    str
        The first suffix that has a corresponding nbmat{suffix} in data.

    Raises
    ------
    KeyError
        If none of the suffixes have corresponding neighbor matrices.
    """
    # In nb_mode=0, there are no neighbor matrices - suffix is unused
    nb_mode = get_nb_mode(data)
    if nb_mode == 0:
        return ""

    for suffix in suffixes:
        if f"nbmat{suffix}" in data:
            return suffix

    raise KeyError(f"No neighbor matrix found for any suffix in {suffixes}")


def is_deterministic(data: dict[str, Tensor]) -> bool:
    """Whether the caller asked for fixed-order reductions (``AIMNet2Calculator(deterministic=True)``).

    The flag is the presence of the ``_deterministic`` key, so reading it is
    static under ``torch.compile`` and costs no device sync.
    """
    return "_deterministic" in data


def _fixed_order_plan(data: dict[str, Tensor], key: str, num_rows: int) -> tuple[Tensor, Tensor, Tensor]:
    """Flat ``data[key]``, the stable order that sorts it, and its per-row counts.

    Together they are the CSR transpose of ``data[key]`` viewed as a map from
    slots to rows of a ``num_rows`` tensor. The plan is cached in ``data`` under
    ``(data[key], its version counter, num_rows)``, so it is rebuilt when
    ``data[key]`` is replaced or modified in place (``copy_``, item
    assignment). A stable sort and ``searchsorted`` build it, so it is
    deterministic and needs no host sync. Under ``torch.compile`` the version
    counter is not traceable, so the plan is rebuilt on every call instead of
    cached; the traced graph sees in-place changes anyway, and the CSE of the
    inductor partitioner merges the repeated sorts of one index.

    Every index must lie in ``[0, num_rows)``, as for ``index_select`` and
    ``index_add``. An index outside it would otherwise drop out of the per-row
    counts and shift later slots into the wrong rows, so building the plan
    asserts the range with ``torch._assert_async``: on CPU this raises a
    ``RuntimeError`` at once; on CUDA it is a device-side assert, like an
    out-of-range ``index_select``, and costs no host sync.
    """
    src = data[key]
    cache = f"_fixed_order_{key}"
    skip_cache = _is_compiling() or src.is_inference()
    if not skip_cache:
        cache_key = [src._version, num_rows]
        cached_meta = data.get(f"{cache}_key")
        if data.get(f"{cache}_src") is src and cached_meta is not None and cached_meta.tolist() == cache_key:
            return data[f"{cache}_idx"], data[f"{cache}_order"], data[f"{cache}_lengths"]
    idx = src.flatten().to(torch.long)
    sorted_idx, order = torch.sort(idx, stable=True)
    bounds = torch.searchsorted(sorted_idx, torch.arange(num_rows + 1, device=idx.device, dtype=idx.dtype))
    # Counts cover every slot only if no index is negative (bounds[0] == 0) or >= num_rows.
    torch._assert_async(
        (bounds[0] == 0) & (bounds[-1] == idx.numel()),
        f"fixed-order reduction: an index in data[{key!r}] is outside [0, {num_rows})",
    )
    lengths = bounds.diff()
    if skip_cache:
        return idx, order, lengths
    data[f"{cache}_src"] = src
    data[f"{cache}_key"] = torch.tensor(cache_key, dtype=torch.int64)
    data[f"{cache}_idx"] = idx
    data[f"{cache}_order"] = order
    data[f"{cache}_lengths"] = lengths
    return idx, order, lengths


class _FixedOrderGather(torch.autograd.Function):
    """``x.index_select(0, idx)`` whose backward sums each row's gradient in ascending slot order.

    The stock backward is an ``index_add`` (CUDA atomics), so the gradient
    rounding depends on thread scheduling. Here it is a sorted-segment sum.
    """

    @staticmethod
    def forward(x: Tensor, idx: Tensor, order: Tensor, lengths: Tensor) -> Tensor:
        return x.index_select(0, idx)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, idx, order, lengths = inputs
        ctx.save_for_backward(idx, order, lengths)

    @staticmethod
    def backward(ctx, grad: Tensor):
        idx, order, lengths = ctx.saved_tensors
        return _FixedOrderSegmentSum.apply(grad, idx, order, lengths), None, None, None

    @staticmethod
    def vmap(info, in_dims, x, idx, order, lengths):
        # Both ops act on dim 0 and carry trailing dims, so the batch dim
        # rides behind dim 0 (segment_reduce has no batching rule of its own).
        if any(d is not None for d in in_dims[1:]):
            raise NotImplementedError("the index plan cannot be batched")
        if in_dims[0] is None:
            return _FixedOrderGather.apply(x, idx, order, lengths), None
        return _FixedOrderGather.apply(x.movedim(in_dims[0], 1), idx, order, lengths), 1


class _FixedOrderSegmentSum(torch.autograd.Function):
    """Sum the rows of ``y`` into ``lengths.numel()`` rows by ``idx``, each in ascending slot order.

    The adjoint of :class:`_FixedOrderGather`; each one's backward is the
    other, so derivatives of any order stay fixed-order.
    """

    @staticmethod
    def forward(y: Tensor, idx: Tensor, order: Tensor, lengths: Tensor) -> Tensor:
        # segment_reduce has no atomics: on CPU, and on CUDA for rank > 1, it
        # sums each segment serially in slot order; on CUDA for 1D input it uses
        # CUB's DeviceSegmentedReduce, a fixed reduction tree per segment. Both
        # orders depend only on the index, so the result is run-to-run
        # reproducible. The serial kernels accumulate in the input dtype, which
        # saturates in half precision (a segment of ones stops at 2048 in fp16,
        # 256 in bf16), so FP16 and BF16 accumulate in FP32 and round once.
        acc = y.float() if y.dtype in (torch.float16, torch.bfloat16) else y
        out = torch.segment_reduce(acc.index_select(0, order), "sum", lengths=lengths, axis=0, unsafe=True)
        return out.to(y.dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, idx, order, lengths = inputs
        ctx.save_for_backward(idx, order, lengths)

    @staticmethod
    def backward(ctx, grad: Tensor):
        idx, order, lengths = ctx.saved_tensors
        return _FixedOrderGather.apply(grad, idx, order, lengths), None, None, None

    @staticmethod
    def vmap(info, in_dims, x, idx, order, lengths):
        # Both ops act on dim 0 and carry trailing dims, so the batch dim
        # rides behind dim 0 (segment_reduce has no batching rule of its own).
        if any(d is not None for d in in_dims[1:]):
            raise NotImplementedError("the index plan cannot be batched")
        if in_dims[0] is None:
            return _FixedOrderSegmentSum.apply(x, idx, order, lengths), None
        return _FixedOrderSegmentSum.apply(x.movedim(in_dims[0], 1), idx, order, lengths), 1


def fixed_order_gather(x: Tensor, data: dict[str, Tensor], key: str) -> Tensor:
    """``x.index_select(0, data[key].flatten())`` with a run-to-run reproducible backward."""
    idx, order, lengths = _fixed_order_plan(data, key, x.shape[0])
    return _FixedOrderGather.apply(x, idx, order, lengths)


def fixed_order_sum(x: Tensor, data: dict[str, Tensor], key: str, num_rows: int) -> Tensor:
    """Sum the rows of ``x`` into ``num_rows`` rows by ``data[key]`` in a fixed order (a reproducible ``index_add``)."""
    idx, order, lengths = _fixed_order_plan(data, key, num_rows)
    return _FixedOrderSegmentSum.apply(x, idx, order, lengths)


def get_ij(x: Tensor, data: dict[str, Tensor], suffix: str = "") -> tuple[Tensor, Tensor]:
    nb_mode = get_nb_mode(data)
    if nb_mode == 0:
        x_i = x.unsqueeze(2)
        x_j = x.unsqueeze(1)
    elif nb_mode == 1:
        x_i = x.unsqueeze(1)
        idx = data[f"nbmat{suffix}"]
        if is_deterministic(data):
            x_j = fixed_order_gather(x, data, f"nbmat{suffix}").unflatten(0, idx.shape)
        else:
            x_j = torch.index_select(x, 0, idx.flatten()).unflatten(0, idx.shape)
    elif nb_mode == 2:
        x_i = x.unsqueeze(2)
        idx = data[f"_nbmat_gather{suffix}"]
        if is_deterministic(data):
            x_j = fixed_order_gather(x.flatten(0, 1), data, f"_nbmat_gather{suffix}").unflatten(0, idx.shape)
        else:
            x_j = torch.index_select(x.flatten(0, 1), 0, idx.flatten()).unflatten(0, idx.shape)
    else:
        raise ValueError(f"Invalid neighbor mode: {nb_mode}")
    return x_i, x_j


def get_i(x: Tensor, data: dict[str, Tensor]) -> Tensor:
    """Get the i-component of pairwise expansion without computing j.

    This is an optimized version of get_ij when only x_i is needed,
    avoiding the expensive index_select operation for x_j.

    Parameters
    ----------
    x : Tensor
        Input tensor to expand.
    data : dict[str, Tensor]
        Data dictionary containing neighbor mode information.

    Returns
    -------
    Tensor
        The i-component with appropriate unsqueeze for the neighbor mode.
    """
    nb_mode = get_nb_mode(data)
    if nb_mode == 0:
        return x.unsqueeze(2)
    elif nb_mode == 1:
        return x.unsqueeze(1)
    elif nb_mode == 2:
        return x.unsqueeze(2)
    else:
        raise ValueError(f"Invalid neighbor mode: {nb_mode}")


def mol_sum(x: Tensor, data: dict[str, Tensor]) -> Tensor:
    nb_mode = get_nb_mode(data)
    if nb_mode in (0, 2):
        res = x.sum(dim=1)
    elif nb_mode == 1:
        assert x.ndim in (
            1,
            2,
        ), "Invalid tensor shape for mol_sum, ndim should be 1 or 2"
        idx = data["mol_idx"].to(torch.long)
        if _is_compiling() and "charge" in data:
            # `charge` carries one entry per molecule and is a genuine model
            # input, so its length is static shape metadata: reading it costs
            # no device sync and no graph break.
            #
            # Deliberately NOT `data["mol_sizes"].shape[0]`, even though it
            # is the same number: this preparation metadata is not a reliable
            # allocation-size source under dynamic tracing.
            #
            # This also keeps CPU fullgraph compilation free of the
            # data-dependent scalar read in the eager branch below.
            out_size = data["charge"].shape[0]
        elif _is_compiling():
            # data dict assembled without `charge`: dynamo handles the .item()
            # graph break, while routing it through a cached scalar tensor
            # trips inductor codegen
            # assuming mol_idx is sorted, replace with max if not
            out_size = int(idx[-1].item()) + 1
        else:
            # number of molecules is cached by calc_masks as a CPU tensor, so
            # reading it does not sync the GPU; compute and cache it here for
            # data dicts that were not built through calc_masks
            if "_num_mol" not in data:
                # assuming mol_idx is sorted, replace with max if not
                data["_num_mol"] = torch.tensor(int(idx[-1].item()) + 1)
            out_size = int(data["_num_mol"].item())

        if is_deterministic(data):
            # Sorted-segment sum instead of scatter_add_'s CUDA atomics.
            return fixed_order_sum(x, data, "mol_idx", out_size)
        if x.ndim == 1:
            shape = (out_size,)
        else:
            idx = idx.unsqueeze(-1).expand(-1, x.shape[1])
            shape = (out_size, x.shape[1])
        if _is_compiling():
            # An unused row keeps compiled scatter/gather buffers larger than
            # the reachable rows. It avoids a PyTorch 2.12 Inductor bug in a
            # compiled size-one scatter reduction followed by a gather, and it
            # also breaks up the PyTorch 2.10 CPU fusion that crashed
            # CppScheduling.try_loop_split (`expected_var_ranges ==
            # extra_indexing_ranges`, fixed upstream in 2.11 by
            # pytorch/pytorch#172301). Slicing the row away preserves the
            # public shape and one dynamic graph also handles larger batches.
            # Eager execution keeps the exact-sized allocation above.
            shape = (shape[0] + 1, *shape[1:])
        res = torch.zeros(shape, device=x.device, dtype=x.dtype)
        res.scatter_add_(0, idx, x)
        if _is_compiling():
            res = res[:out_size]
    else:
        raise ValueError(f"Invalid neighbor mode: {nb_mode}")
    return res
