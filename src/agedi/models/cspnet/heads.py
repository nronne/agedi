from typing import Dict

import torch
import torch.nn as nn

from agedi.models.gemnet.heads import TypesScore as _LinearTypesScore
from agedi.models.graph_translator import CELL, IDX_M, SCALAR
from agedi.models.head import Head


class PositionsScore(Head):
    """Cartesian positions score from the invariant features of CSPNet.

    DiffCSP predicts the score of the fractional coordinates, three invariant
    numbers per atom.  AGeDi's position noisers work in Cartesian coordinates, so
    the three numbers are used as coefficients of the lattice vectors, which are
    scaled to unit cell volume to keep the output independent of the cell size.

    DiffCSP reads the coordinates out with one linear layer.  An MLP is used here
    because the diffusion time enters at this point, not inside the backbone.

    Parameters
    ----------
    input_dim_scalar : int
        Dimension of the scalar features, including conditioning.
    hidden_dim : int
        Size of the hidden layer.
    """

    _key = "pos"

    def __init__(
        self, input_dim_scalar: int = 66, hidden_dim: int = 64, **kwargs
    ) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim_scalar, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3, bias=False),
        )

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {
            **super().get_hparams(),
            "input_dim_scalar": self.input_dim_scalar,
            "hidden_dim": self.hidden_dim,
        }

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the positions score, shape ``(n_nodes, 3)``."""
        cell = batch[CELL]
        length = torch.linalg.det(cell).abs() ** (1 / 3)
        cell = (cell / length.view(-1, 1, 1))[batch[IDX_M]]
        return torch.einsum("ni,nij->nj", self.net(batch[SCALAR]), cell)


class TypesScore(_LinearTypesScore):
    """Types score: a zero-initialised linear map of the scalar features."""
