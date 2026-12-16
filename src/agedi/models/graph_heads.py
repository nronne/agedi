"""Score heads shared by the backbones that use ``GraphTranslator``."""

from typing import Dict

import torch
import torch.nn as nn

from agedi.models.graph_translator import SCALAR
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
