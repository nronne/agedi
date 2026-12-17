"""Conditioning of a backbone at its input."""

from typing import Dict

import torch
import torch.nn as nn

from agedi.models.graph_translator import CONDITIONING


class InputConditioning(nn.Module):
    """Mix the conditioning into the atom embeddings, before message passing.

    A linear layer on the concatenation of both, as in DiffCSP and MatterGen.
    A backbone using it sets ``conditioning_dim`` to a positive number, which
    makes :class:`~agedi.models.ScoreModel` pass the conditioning to the backbone
    instead of appending it to the representation.

    Without a conditioning in the batch, as when the backbone is shared with a
    force field, zeros are used.

    Parameters
    ----------
    n_features : int
        Size of the atom embeddings.
    conditioning_dim : int
        Total size of all conditionings.
    """

    def __init__(self, n_features: int, conditioning_dim: int) -> None:
        """Initialise the layer."""
        super().__init__()
        self.conditioning_dim = conditioning_dim
        self.linear = nn.Linear(n_features + conditioning_dim, n_features)

    def forward(self, h: torch.Tensor, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the conditioned embeddings, with the shape of *h*."""
        c = batch.get(CONDITIONING)
        if c is None:
            c = h.new_zeros(h.shape[0], self.conditioning_dim)
        return self.linear(torch.cat([h, c], dim=-1))
