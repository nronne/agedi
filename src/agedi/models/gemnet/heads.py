from typing import Dict

import torch

from agedi.models.gemnet.gemnet import LATTICE, Dense
from agedi.models.graph_heads import LinearTypesScore, to_fractional
from agedi.models.graph_translator import IDX_I, IDX_M, N_ATOMS, VECTOR
from agedi.models.head import Head
from agedi.utils.lattice import free_components


class PositionsScore(Head):
    """Positions score of MatterGen: GemNet's direct forces.

    MatterGen sums ``F_ij r_ij / |r_ij|`` over the neighbours, where ``F_ij`` adds
    up, over all output blocks, a linear map of per-edge features.  The vector
    features of :class:`~agedi.models.gemnet.GemNet` are the same sums for every
    channel, so one linear map of the channels remains to be done here.

    MatterGen has a separate linear map in every output block, where this head
    shares one.  That does not restrict the function: each block also multiplies
    its features by a learned linear map of the radial basis, which can absorb the
    difference.

    Parameters
    ----------
    input_dim_vector : int
        Number of vector channels.
    """

    _key = "pos"

    def __init__(self, input_dim_vector: int = 64, **kwargs) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dim_vector = input_dim_vector
        self.net = Dense(input_dim_vector, 1, activation=False)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {**super().get_hparams(), "input_dim_vector": self.input_dim_vector}

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the positions score, shape ``(n_nodes, 3)``."""
        return self.net(batch[VECTOR]).squeeze(-1)


class FractionalPositionsScore(PositionsScore):
    """Fractional positions score of MatterGen: direct forces over the cell."""

    _key = "frac"

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the fractional score, shape ``(n_nodes, 3)``."""
        return to_fractional(super()._score(batch), batch)


class CellScore(Head):
    r"""Cell score of MatterGen.

    The mean over the edges of a structure of
    :math:`\phi_{ij}\,\hat r_{ij}^T \hat r_{ij}`, where :math:`\phi_{ij}` adds up,
    over all blocks, a linear map of per-edge features.  A backbone with
    ``lattice=True`` provides these sums for every channel, so one linear map of
    the channels remains, shared by the blocks as in :class:`PositionsScore`.

    The result rotates with the structure.  It is the noise of the symmetric cell
    in the orientation that :class:`~agedi.diffusion.noisers.Cell` gives it.

    Parameters
    ----------
    input_dim : int
        Number of channels.
    """

    _key = "cell"

    def __init__(self, input_dim: int = 64, **kwargs) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.net = Dense(input_dim, 1, activation=False)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {**super().get_hparams(), "input_dim": self.input_dim}

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict a symmetric matrix of shape ``(n_graphs, 3, 3)``."""
        per_atom = self.net(batch[LATTICE]).squeeze(-1)
        n_graphs = len(batch[N_ATOMS])
        total = per_atom.new_zeros(n_graphs, 6).index_add(0, batch[IDX_M], per_atom)
        n_edges = torch.bincount(batch[IDX_M][batch[IDX_I]], minlength=n_graphs)
        values = total / n_edges.clamp(min=1).unsqueeze(-1)

        rows, cols = free_components("full")
        score = values.new_zeros(n_graphs, 3, 3)
        score[:, rows, cols] = values
        score[:, cols, rows] = values
        return score


class TypesScore(LinearTypesScore):
    """Types score: a zero-initialised linear map of the scalar features."""
