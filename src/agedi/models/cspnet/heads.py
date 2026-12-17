from typing import Dict

import torch
import torch.nn as nn

from agedi.models.graph_heads import LinearTypesScore
from agedi.models.graph_translator import CELL, IDX_M, N_ATOMS, SCALAR
from agedi.models.head import Head
from agedi.utils.lattice import check_cell_dof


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


class FractionalPositionsScore(Head):
    """Fractional positions score of DiffCSP: a linear map without bias.

    Parameters
    ----------
    input_dim_scalar : int
        Dimension of the scalar features.
    """

    _key = "frac"

    def __init__(self, input_dim_scalar: int = 64, **kwargs) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.net = nn.Linear(input_dim_scalar, 3, bias=False)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {**super().get_hparams(), "input_dim_scalar": self.input_dim_scalar}

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the fractional score, shape ``(n_nodes, 3)``."""
        return self.net(batch[SCALAR])


class CellScore(Head):
    r"""Cell score of DiffCSP, for the symmetric cell that AGeDi diffuses.

    DiffCSP maps the mean of the atom features linearly, without bias, to a
    matrix :math:`M` and predicts the noise :math:`M L` of the lattice
    :math:`L`.  Here :math:`L` is the symmetric cell that
    :class:`~agedi.diffusion.noisers.Cell` produces and its noise is symmetric
    as well, so the symmetric part of :math:`M L` is returned.  That does not
    restrict the prediction.

    AGeDi's cell noise is relative to the size of the structure, unlike
    DiffCSP's, so :math:`L` is divided by :math:`n^{1/3}` for *n* atoms, or
    :math:`n^{1/2}` if only **a** and **b** are generated.

    Parameters
    ----------
    input_dim_scalar : int
        Dimension of the scalar features.
    dof : str
        Free cell components, as for :class:`~agedi.diffusion.noisers.Cell`.
    """

    _key = "cell"

    def __init__(self, input_dim_scalar: int = 64, dof: str = "full", **kwargs) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.dof = check_cell_dof(dof)
        self.net = nn.Linear(input_dim_scalar, 9, bias=False)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {
            **super().get_hparams(),
            "input_dim_scalar": self.input_dim_scalar,
            "dof": self.dof,
        }

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict a symmetric matrix of shape ``(n_graphs, 3, 3)``."""
        features, cell = batch[SCALAR], batch[CELL]
        n_atoms = batch[N_ATOMS].view(-1, 1).to(features.dtype)
        pooled = features.new_zeros(len(cell), features.shape[1])
        pooled = pooled.index_add(0, batch[IDX_M], features) / n_atoms

        length = n_atoms ** (1 / 2 if self.dof == "inplane" else 1 / 3)
        noise = self.net(pooled).view(-1, 3, 3) @ (cell / length.unsqueeze(-1))
        return 0.5 * (noise + noise.transpose(1, 2))


class TypesScore(LinearTypesScore):
    """Types score: a zero-initialised linear map of the scalar features."""
