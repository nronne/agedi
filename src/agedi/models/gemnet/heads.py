from typing import Dict

import torch

from agedi.models.gemnet.gemnet import Dense
from agedi.models.graph_heads import LinearTypesScore
from agedi.models.graph_translator import VECTOR
from agedi.models.head import Head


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


class TypesScore(LinearTypesScore):
    """Types score: a zero-initialised linear map of the scalar features."""
