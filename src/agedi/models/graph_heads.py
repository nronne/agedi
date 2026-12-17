"""Score heads shared by the backbones that use ``GraphTranslator``."""

from typing import Dict

import torch
import torch.nn as nn

from agedi.models.graph_translator import CELL, IDX_M, N_ATOMS, SCALAR
from agedi.models.head import Head


class LinearTypesScore(Head):
    """Types score: a zero-initialised linear map of the scalar features.

    As in MatterGen and DiffCSP, and identical to the PaiNN head.

    Parameters
    ----------
    input_dim_scalar : int
        Dimension of the scalar features.
    n_classes : int
        Number of atom types; must match the ``Types`` noiser.
    """

    _key = "x"

    def __init__(
        self, input_dim_scalar: int = 66, n_classes: int = 100, **kwargs
    ) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.n_classes = n_classes
        self.net = nn.Linear(input_dim_scalar, n_classes)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {
            **super().get_hparams(),
            "input_dim_scalar": self.input_dim_scalar,
            "n_classes": self.n_classes,
        }

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the types score, shape ``(n_nodes, n_classes)``."""
        return self.net(batch[SCALAR])


#: Thickness in Å below which a cell counts as collapsed, see to_fractional.
_MIN_THICKNESS = 0.5


def to_fractional(
    vectors: torch.Tensor, batch: Dict[str, torch.Tensor]
) -> torch.Tensor:
    r"""Convert Cartesian vectors ``(n_nodes, 3)`` to fractional ones.

    Generated cells can be almost flat while they are still noisy, and dividing
    by them would give unbounded scores.  Instead of :math:`L^{-1}` this uses
    :math:`L^T (L L^T + \epsilon^2)^{-1}` with :math:`\epsilon` = 0.5 Å.  The two
    differ by less than 4 % in directions in which the cell is thicker than 2.5 Å.
    """
    cell = batch[CELL]
    transposed = cell.transpose(1, 2)
    damping = _MIN_THICKNESS**2 * torch.eye(3, dtype=cell.dtype, device=cell.device)
    inverse = transposed @ torch.linalg.inv(cell @ transposed + damping)
    return torch.einsum("ni,nij->nj", vectors, inverse[batch[IDX_M]])


class FrozenCellScore(Head):
    """Zero score for a ``Cell`` noiser with ``dof="frozen"``, which ignores it."""

    _key = "cell"

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return zeros of shape ``(n_graphs, 3, 3)``."""
        return batch[CELL].new_zeros(len(batch[N_ATOMS]), 3, 3)
