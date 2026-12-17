"""Symmetric representation of the unit cell.

Cells are matrices with the lattice vectors as rows, so every cell factorises
uniquely as ``cell = S @ R`` with ``S`` symmetric positive (semi-)definite and
``R`` orthogonal.  ``S`` holds the six physical degrees of freedom and does not
change when the structure is rotated; ``R`` is the orientation.
"""

from typing import Tuple

import torch

#: Which part of the cell is free: nothing, the in-plane block of a 2D
#: material (a and b in the xy plane, c along z), or all six components.
CELL_DOFS = ("frozen", "inplane", "full")

#: Independent entries of the symmetric cell, as (row, column) indices.
_FREE_COMPONENTS = {
    "frozen": ((), ()),
    "inplane": ((0, 1, 0), (0, 1, 1)),
    "full": ((0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)),
}

#: Largest out-of-plane component (Å) accepted in the in-plane regime.
_INPLANE_TOLERANCE = 1e-3


def check_cell_dof(dof: str) -> str:
    """Return *dof* if it names a known regime, else raise ``ValueError``."""
    if dof not in CELL_DOFS:
        raise ValueError(f"cell dof must be one of {CELL_DOFS}, got {dof!r}")
    return dof


def free_components(dof: str) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Row and column indices of the independent free cell entries."""
    return _FREE_COMPONENTS[check_cell_dof(dof)]


def check_inplane_cell(cell: torch.Tensor) -> None:
    """Raise if a and b leave the xy plane or c is not along z.

    Parameters
    ----------
    cell : torch.Tensor
        Cells of shape ``(n, 3, 3)``.
    """
    off = torch.cat([cell[:, :2, 2], cell[:, 2, :2]], dim=-1)
    if (off.abs() > _INPLANE_TOLERANCE).any():
        raise ValueError(
            "The in-plane cell regime needs a and b in the xy plane and c "
            "along z. Rotate the structures accordingly first."
        )


def symmetrize_cell(
    cell: torch.Tensor, dof: str = "full"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split cells into their symmetric part and their orientation.

    In the ``"inplane"`` regime only the 2x2 block of a and b is symmetrised;
    c and the out-of-plane components are returned untouched.  ``"frozen"``
    returns the cell as it is.

    For a left-handed cell ``R`` contains a reflection, so ``S`` describes the
    mirror image of the structure.

    Parameters
    ----------
    cell : torch.Tensor
        Cells of shape ``(n, 3, 3)`` with lattice vectors as rows.
    dof : str
        One of :data:`CELL_DOFS`.

    Returns
    -------
    S, R : torch.Tensor
        Both of shape ``(n, 3, 3)``, with ``cell = S @ R``.
    """
    check_cell_dof(dof)
    d = {"frozen": 0, "inplane": 2, "full": 3}[dof]
    sym = cell.clone()
    rot = torch.eye(3, dtype=cell.dtype, device=cell.device).repeat(len(cell), 1, 1)
    if d == 0:
        return sym, rot

    u, s, vh = torch.linalg.svd(cell[:, :d, :d])
    block = u @ torch.diag_embed(s) @ u.transpose(1, 2)
    sym[:, :d, :d] = 0.5 * (block + block.transpose(1, 2))
    rot[:, :d, :d] = u @ vh
    return sym, rot
