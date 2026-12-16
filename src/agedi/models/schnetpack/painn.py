"""PaiNN with normalised features."""

from typing import Tuple

import torch
from schnetpack.representation import PaiNN
from torch import nn


class NormalizedMixing(nn.Module):
    r"""Normalise the output of a PaiNN mixing block.

    Scalar features get a layer norm.  Vector features are divided by
    :math:`\sqrt{1 + \langle |v|^2 \rangle}`, the mean taken over the features
    of an atom, which bounds them but leaves small vectors unchanged.  Both
    preserve equivariance.

    Parameters
    ----------
    mixing : torch.nn.Module
        The mixing block.
    n_atom_basis : int
        Number of features.
    """

    def __init__(self, mixing: nn.Module, n_atom_basis: int) -> None:
        super().__init__()
        self.mixing = mixing
        self.norm = nn.LayerNorm(n_atom_basis)

    def forward(
        self, q: torch.Tensor, mu: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mix scalar features ``(n, 1, f)`` and vector features ``(n, 3, f)``."""
        q, mu = self.mixing(q, mu)
        square = mu.square().sum(dim=1, keepdim=True).mean(dim=2, keepdim=True)
        return self.norm(q), mu / torch.sqrt(1 + square)


class NormalizedPaiNN(PaiNN):
    """PaiNN with :class:`NormalizedMixing` after every interaction.

    PaiNN sums over neighbours and multiplies vectors by functions of their
    length, so its features grow with the density.  When the cell is diffused,
    some noisy structures are many times denser than any real one, and the
    features, loss and gradients of plain PaiNN overflow.

    Takes the arguments of :class:`schnetpack.representation.PaiNN`.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.mixing = nn.ModuleList(
            NormalizedMixing(mixing, self.n_atom_basis) for mixing in self.mixing
        )
