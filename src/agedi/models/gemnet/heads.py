from typing import Dict

import torch
import torch.nn as nn

from agedi.models.graph_translator import SCALAR, VECTOR
from agedi.models.head import Head


class PositionsScore(Head):
    """Positions score from the directional edge contributions of GemNet.

    The backbone provides ``v_ic = sum_j f_ijc * r_ij / |r_ij|`` for every
    channel ``c``.  The score is ``s_i = sum_c g_c(h_i) v_ic``, with ``g`` an MLP
    of the conditioned scalar features ``h_i``.  This equals GemNet's sum of
    directional edge contributions, with edge weights ``sum_c g_c(h_i) f_ijc``
    that depend on the diffusion time through ``h_i``.

    Parameters
    ----------
    input_dim_scalar : int
        Dimension of the scalar features, including conditioning.
    input_dim_vector : int
        Number of vector channels.
    """

    _key = "pos"

    def __init__(
        self, input_dim_scalar: int = 66, input_dim_vector: int = 64, **kwargs
    ) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.input_dim_vector = input_dim_vector
        self.gate = nn.Sequential(
            nn.Linear(input_dim_scalar, input_dim_vector),
            nn.SiLU(),
            nn.Linear(input_dim_vector, input_dim_vector),
        )

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {
            **super().get_hparams(),
            "input_dim_scalar": self.input_dim_scalar,
            "input_dim_vector": self.input_dim_vector,
        }

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the positions score, shape ``(n_nodes, 3)``."""
        return torch.einsum("nc,nxc->nx", self.gate(batch[SCALAR]), batch[VECTOR])


class TypesScore(Head):
    """Types score: a zero-initialised linear map of the scalar features.

    Identical to the PaiNN head, so that backbones are compared with the same
    read-out.

    Parameters
    ----------
    input_dim_scalar : int
        Dimension of the scalar features, including conditioning.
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
