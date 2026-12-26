import os
import warnings
from collections.abc import Mapping, Sequence
from contextlib import suppress
from numbers import Integral
from typing import Any

import torch
from torch import Tensor, nn

from aimnet.models.artifact_validation import is_explicit_local_path

from .calculator import AIMNet2Calculator
from .model_registry import get_family_policy, get_registry_model_family, try_resolve_registry_model_name
from .resolve import _HF_ID_RE


def _ensemble_stats(key: str, values: list[Tensor] | tuple[Tensor, ...]) -> dict[str, Tensor]:
    stacked = torch.stack(values)
    mean = stacked.mean(dim=0)
    out = {key: mean}
    if key in ("energy", "charges"):
        out[f"{key}_std"] = stacked.std(dim=0, correction=0)
    elif key == "forces":
        var = (stacked - mean.unsqueeze(0)).square().sum(dim=-1).mean(dim=0)
        is_zero = var == 0
        safe_var = torch.where(is_zero, torch.ones_like(var), var)
        forces_std = torch.where(is_zero, torch.zeros_like(var), safe_var.sqrt())
        out["forces_std"] = forces_std
        out["max_force_std"] = forces_std.amax(dim=-1)
    return out


def _validate_member_indices(indices: Sequence[int], upper: int | None = None) -> list[int]:
    validated: list[int] = []
    seen: set[int] = set()
    for index in indices:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise ValueError(f"member index {index!r} must be an integer.")
        idx = int(index)
        if idx < 0 or (upper is not None and idx >= upper):
            msg = (
                f"member index {index!r} is out of range for {upper} ensemble members."
                if upper is not None
                else f"member index {index!r} must be non-negative."
            )
            raise ValueError(msg)
        if idx in seen:
            raise ValueError(f"duplicate member index {idx!r} in ensemble members.")
        seen.add(idx)
        validated.append(idx)
    return validated


def _select_members(all_members: tuple[str, ...], indices: Sequence[int]) -> list[str]:
    return [all_members[idx] for idx in _validate_member_indices(indices, upper=len(all_members))]


def _resolve_model_family(spec: Any, calc: AIMNet2Calculator) -> str | None:
    if isinstance(spec, str) and not is_explicit_local_path(spec):
        name = try_resolve_registry_model_name(spec)
        if name is not None:
            with suppress(ValueError):
                return get_registry_model_family(name)
    for owner in (calc, getattr(calc, "model", None)):
        meta = getattr(owner, "metadata", None)
        if isinstance(meta, Mapping):
            fam = meta.get("family")
            if isinstance(fam, str) and fam:
                return fam
    return None


def _normalize_device(dev: str | torch.device) -> str:
    d = torch.device(dev)
    if d.type == "cpu":
        return "cpu"
    idx = d.index
    if idx is None and d.type == "cuda":
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    return f"{d.type}:{idx}" if idx is not None else d.type


def _pin_hf_revision(repo_id: str, calculator_kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        from huggingface_hub import HfApi

        sha = HfApi().model_info(
            repo_id,
            revision=calculator_kwargs.get("revision"),
            token=calculator_kwargs.get("token"),
        ).sha
        if sha:
            return {**calculator_kwargs, "revision": sha}
    except Exception as exc:
        warnings.warn(
            f"Could not pin Hugging Face revision for {repo_id!r} ({exc}); "
            "each ensemble member will resolve independently.",
            UserWarning,
            stacklevel=3,
        )
    return calculator_kwargs


class AIMNet2EnsembleCalculator:
    """Average AIMNet2 predictions and report ensemble disagreement.

    Parameters
    ----------
    models : str | Sequence[AIMNet2Calculator | str | nn.Module]
        Registry family, registry model name or alias, Hugging Face repo/dir,
        or sequence of models and calculators.
    members : Sequence[int] | None
        Zero-based member indices selecting from a registry family or a
        Hugging Face ensemble. By default, use all members of a registry family.
    **calculator_kwargs
        Keyword arguments forwarded when constructing member calculators.
    """

    def __init__(
        self,
        models: str | Sequence[AIMNet2Calculator | str | nn.Module],
        *,
        members: Sequence[int] | None = None,
        **calculator_kwargs: Any,
    ) -> None:
        raw_specs: list[Any] = []
        if isinstance(models, str):
            policy = get_family_policy(models)
            if (
                not policy.members
                and not is_explicit_local_path(models)
                and (name := try_resolve_registry_model_name(models)) is not None
            ):
                with suppress(ValueError):
                    policy = get_family_policy(get_registry_model_family(name))
            if policy.members:
                selected = list(policy.members) if members is None else _select_members(policy.members, members)
                raw_specs = selected
                self._calculators = [AIMNet2Calculator(model, **calculator_kwargs) for model in selected]
            elif members is not None and (
                os.path.isdir(models)
                or (not is_explicit_local_path(models) and not os.path.exists(models) and bool(_HF_ID_RE.match(models)))
            ):
                idx_list = _validate_member_indices(members)
                member_kwargs = (
                    calculator_kwargs if os.path.isdir(models) else _pin_hf_revision(models, calculator_kwargs)
                )
                raw_specs = [models] * len(idx_list)
                self._calculators = [AIMNet2Calculator(models, ensemble_member=i, **member_kwargs) for i in idx_list]
            else:
                raise ValueError(
                    f"No ensemble members found for {models!r}. Pass a registry family, a Hugging Face ensemble "
                    "with members, or a sequence of models."
                )
        else:
            if members is not None:
                raise ValueError("members is only supported when models is a string.")
            if isinstance(models, nn.Module):
                raise TypeError("models must be a string or a sequence of models/calculators, not a single nn.Module.")
            raw_specs = list(models)
            self._calculators = [
                model if isinstance(model, AIMNet2Calculator) else AIMNet2Calculator(model, **calculator_kwargs)
                for model in raw_specs
            ]
        if not self._calculators:
            raise ValueError("An ensemble requires at least one member.")

        families = {
            fam for spec, calc in zip(raw_specs, self._calculators, strict=True)
            if (fam := _resolve_model_family(spec, calc)) is not None
        }
        if len(families) > 1:
            raise ValueError(
                f"Cannot ensemble models from incompatible families with different energy scales: {sorted(families)}"
            )

        devices = {
            _normalize_device(dev)
            for calc in self._calculators
            if isinstance((dev := getattr(calc, "device", None)), (str, torch.device))
        }
        if len(devices) > 1:
            raise ValueError(f"All ensemble members must be on the same device; got {sorted(devices)}")

    def eval(
        self,
        data: dict[str, Any],
        forces: bool = False,
        stress: bool = False,
        hessian: bool = False,
        *,
        validate_species: bool = True,
    ) -> dict[str, Any]:
        """Return shared prediction means and ensemble disagreement.

        ``energy_std`` and ``charges_std`` are population standard deviations.
        ``forces_std`` is the RMS Euclidean deviation per atom in eV/Å, and
        ``max_force_std`` is its maximum over the atom axis (per structure for
        single, dense batched, and ragged inputs; global for flat ``mol_idx``).
        Ragged outputs retain their per-structure lists.
        """
        results = [
            calc.eval(dict(data), forces=forces, stress=stress, hessian=hessian, validate_species=validate_species)
            for calc in self._calculators
        ]
        requested = [key for key, flag in (("forces", forces), ("stress", stress), ("hessian", hessian)) if flag]
        for key in requested:
            if not all(key in result for result in results):
                raise ValueError(f"Requested output {key!r} was missing from one or more ensemble members.")

        out: dict[str, Any] = {}
        for key in results[0]:
            if any(key not in result for result in results[1:]):
                continue
            values = [result[key] for result in results]
            if all(isinstance(value, Tensor) and value.is_floating_point() for value in values):
                out.update(_ensemble_stats(key, values))
            elif all(
                isinstance(value, list) and all(isinstance(t, Tensor) and t.is_floating_point() for t in value)
                for value in values
            ):
                out[key] = []
                for tensors in zip(*values, strict=True):
                    for name, value in _ensemble_stats(key, tensors).items():
                        out.setdefault(name, []).append(value)
        return out

    __call__ = eval
