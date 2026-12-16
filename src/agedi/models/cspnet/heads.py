from typing import Dict

import torch
import torch.nn as nn

from agedi.models.graph_heads import LinearTypesScore
from agedi.models.graph_translator import CELL, IDX_M, SCALAR
from agedi.models.head import Head


class PositionsScore(Head):
    """Positions score of DiffCSP, converted to Cartesian coordinates.

    DiffCSP predicts the score of the fractional coordinates, three invariant
    numbers per atom, with a linear map without bias.  AGeDi's position noisers
    work in Cartesian coordinates, so the three numbers are used as coefficients
    of the lattice vectors, which are scaled to unit cell volume to keep the
    output independent of the cell size.

    Parameters
    ----------
    input_dim_scalar : int
        Dimension of the scalar features.
    """

    _key = "pos"

    def __init__(self, input_dim_scalar: int = 64, **kwargs) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.net = nn.Linear(input_dim_scalar, 3, bias=False)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {**super().get_hparams(), "input_dim_scalar": self.input_dim_scalar}

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the positions score, shape ``(n_nodes, 3)``."""
        cell = batch[CELL]
        length = torch.linalg.det(cell).abs() ** (1 / 3)
        cell = (cell / length.view(-1, 1, 1))[batch[IDX_M]]
        return torch.einsum("ni,nij->nj", self.net(batch[SCALAR]), cell)


class TypesScore(LinearTypesScore):
    """Types score: a zero-initialised linear map of the scalar features."""
