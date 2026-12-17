"""Convert the outputs of MatterGen's network to the scores AGeDi expects."""

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from agedi.diffusion.noisers.types import LogLinearNoiseSchedule
from agedi.models.graph_translator import CELL, IDX_M, SCALAR, VECTOR
from agedi.models.head import Head
from agedi.models.mattergen.network import LATTICE
from agedi.models.mattergen.translator import TIME

#: Added to the logits of excluded elements: a probability of about 1e-13.
_EXCLUDED = -30.0


class FractionalPositionsScore(Head):
    """Noise of the fractional coordinates, from the network's positions output."""

    _key = "frac"

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict one fractional vector per atom."""
        # inv_ex does not raise for a singular cell; the noiser treats the
        # resulting non-finite values as a zero score.
        inverse = torch.linalg.inv_ex(batch[CELL]).inverse[batch[IDX_M]]
        return -(batch[VECTOR].transpose(1, 2) @ inverse).squeeze(1)


class CellScore(Head):
    """Noise of the symmetric cell, from the network's lattice output."""

    _key = "cell"

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict a symmetric matrix of shape ``(n_graphs, 3, 3)``."""
        return -batch[LATTICE]


class TypesScore(Head):
    r"""Types score from MatterGen's prediction of the clean element.

    MatterGen predicts the probabilities :math:`p(z)` of the clean element of a masked
    atom.  :class:`~agedi.diffusion.noisers.Types` needs the logarithm of the ratio
    of the marginals :math:`p_t(z) / p_t(\mathrm{mask})`.  An atom is unmasked with
    probability :math:`e^{-\sigma}`, so the ratio is exactly

    .. math::
        \frac{p(z)\, e^{-\sigma}}{1 - e^{-\sigma}} = \frac{p(z)}{e^\sigma - 1}.

    Parameters
    ----------
    input_dim_scalar : int
        Size of the atom embeddings.
    n_classes : int
        Number of atom types including the mask, which has index 0.
    eps : float
        As in the :class:`~agedi.diffusion.noisers.types.LogLinearNoiseSchedule` of
        the ``Types`` noiser, which must be used with this head.
    allowed_elements : Sequence[int], optional
        Atomic numbers that may be generated.  Others are practically excluded in
        evaluation mode, and left alone in training mode.  Defaults to all.
    """

    _key = "x"

    def __init__(
        self,
        input_dim_scalar: int = 512,
        n_classes: int = 101,
        eps: float = 1e-3,
        allowed_elements: Optional[Sequence[int]] = None,
        **kwargs,
    ) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.n_classes = n_classes
        self.schedule = LogLinearNoiseSchedule(eps)
        self.net = nn.Linear(input_dim_scalar, n_classes)

        self.allowed_elements = None
        penalty = torch.zeros(n_classes - 1)
        if allowed_elements is not None:
            self.allowed_elements = [int(z) for z in allowed_elements]
            # Finite, so that the validation loss stays finite for other elements.
            penalty[:] = _EXCLUDED
            penalty[[z - 1 for z in self.allowed_elements]] = 0.0
        self.register_buffer("penalty", penalty, persistent=False)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {
            **super().get_hparams(),
            "input_dim_scalar": self.input_dim_scalar,
            "n_classes": self.n_classes,
            "eps": self.schedule.eps,
            "allowed_elements": self.allowed_elements,
        }

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the types score, shape ``(n_nodes, n_classes)``."""
        # The clean element is never the mask.
        logits = self.net(batch[SCALAR])[:, 1:]
        if not self.training:
            logits = logits + self.penalty
        log_p = torch.log_softmax(logits, dim=-1)
        sigma = self.schedule.total_noise(batch[TIME].view(-1, 1))
        log_ratio = log_p - torch.log(torch.expm1(sigma))
        return torch.cat([torch.zeros_like(log_ratio[:, :1]), log_ratio], dim=-1)
