import os
from collections.abc import Sequence
from contextlib import suppress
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
        forces_std = (stacked - mean.unsqueeze(0)).square().sum(dim=-1).mean(dim=0).sqrt()
        out["forces_std"] = forces_std
        out["max_force_std"] = forces_std.amax(dim=-1)
    return out


def _select_members(all_members: tuple[str, ...], indices: Sequence[int]) -> list[str]:
    selected: list[str] = []
    for index in indices:
        if type(index) is not int or index < 0 or index >= len(all_members):
            raise ValueError(f"member index {index!r} is out of range for {len(all_members)} ensemble members.")
        selected.append(all_members[index])
    return selected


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
                selected = policy.members if members is None else _select_members(policy.members, members)
                self._calculators = [AIMNet2Calculator(model, **calculator_kwargs) for model in selected]
            elif members is not None and (
                os.path.isdir(models)
                or (not is_explicit_local_path(models) and not os.path.exists(models) and bool(_HF_ID_RE.match(models)))
            ):
                self._calculators = [AIMNet2Calculator(models, ensemble_member=i, **calculator_kwargs) for i in members]
            else:
                raise ValueError(
                    f"No ensemble members found for {models!r}. Pass a registry family, a Hugging Face ensemble "
                    "with members, or a sequence of models."
                )
        else:
            if members is not None:
                raise ValueError("members is only supported when models is a string.")
            self._calculators = [
                model if isinstance(model, AIMNet2Calculator) else AIMNet2Calculator(model, **calculator_kwargs)
                for model in models
            ]
        if not self._calculators:
            raise ValueError("An ensemble requires at least one member.")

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
        out: dict[str, Any] = {}
        for key in results[0]:
            if any(key not in result for result in results[1:]):
                continue
            values = [result[key] for result in results]
            if all(isinstance(value, Tensor) for value in values):
                out.update(_ensemble_stats(key, values))
            elif all(isinstance(value, list) for value in values):
                out[key] = []
                for tensors in zip(*values, strict=True):
                    for name, value in _ensemble_stats(key, tensors).items():
                        out.setdefault(name, []).append(value)
        return out

    __call__ = eval
