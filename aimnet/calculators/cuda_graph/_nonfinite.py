"""Non-finite coordinates in a captured graph, which returns NaN for them instead of raising (see ``cache.py``).

The model does not pass them on: such an atom fails every cutoff comparison, drops out of the neighbor lists, and
leaves finite, wrong results. The captured functions therefore mark the outputs of the affected structures themselves.
"""

from __future__ import annotations

import torch
from torch import Tensor


class NonfiniteCoordinatesError(ValueError):
    """A graph would have to be recorded again with NaN or infinite coordinates."""


def nonfinite_mark(coord: Tensor, pads: Tensor | None = None) -> Tensor:
    """One value per structure of ``coord`` (``[B, N, 3]``): ``+0.0``, or NaN if a coordinate is NaN or infinite.

    Atoms in ``pads`` (``[B, N]``, True at zero-number atoms) may have any coordinates. ``x - x`` is ``+0.0`` for every
    finite ``x``, so the sum cannot overflow."""
    coord = coord.detach()
    if pads is not None:
        coord = torch.where(pads.unsqueeze(-1), 0.0, coord)
    return (coord - coord).sum(dim=(1, 2))


@torch.no_grad()
def mark_outputs(
    mark: Tensor, energy: Tensor, forces: Tensor | None, charges: Tensor
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Turn every output of the structures marked NaN into NaN, padding included.

    Subtracting ``+0.0`` returns every value, ``-0.0`` included, unchanged, so the other results stay bitwise the
    same."""
    forces = None if forces is None else forces - mark.view(-1, 1, 1)
    return energy - mark, forces, charges - mark.view(-1, 1)
