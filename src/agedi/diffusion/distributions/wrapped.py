import math
from typing import Optional

import torch

from agedi.data import AtomsGraph
from agedi.diffusion.distributions import Distribution


class UniformTorus(Distribution):
    """Uniform distribution of fractional coordinates on ``[0, 1)^3``."""

    def _setup(self, batch: AtomsGraph) -> None:
        self.shape = (int(batch.n_atoms.sum().item()), 3)
        self.device = batch.pos.device

    def _sample(self, shape: Optional[torch.Size] = None, **kwargs) -> torch.Tensor:
        return torch.rand(shape if shape is not None else self.shape, device=self.device)


def wrap_unit(x: torch.Tensor) -> torch.Tensor:
    """Wrap *x* to ``[0, 1)``.

    Unlike ``x % 1``, never returns exactly 1 for tiny negative input.
    """
    x = x - torch.floor(x)
    return torch.where(x >= 1.0, torch.zeros_like(x), x)


def wrapped_normal_score(
    x: torch.Tensor, mean: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    r"""Score of a normal distribution wrapped onto the unit torus.

    The covariance is diagonal, so every component is handled on its own:

    .. math::
        \partial_x \log \sum_k \mathcal{N}(x - \mu + k;\, 0, \sigma^2)

    Narrow distributions use this sum over images and wide ones its Fourier
    series.  Each converges to machine precision with three terms in its
    range, whereas the image sum alone is inaccurate for wide distributions.

    Parameters
    ----------
    x, mean : torch.Tensor
        Points and means, any shape.
    sigma : torch.Tensor
        Standard deviation before wrapping, broadcastable to *x*.

    Returns
    -------
    torch.Tensor
        The score, periodic in every component of *x* with period one.
    """
    d = x - mean
    d = (d - torch.round(d)).unsqueeze(-1)
    sigma = sigma.expand_as(x).unsqueeze(-1)
    wide = sigma > 0.5

    narrow_sigma = torch.where(wide, torch.full_like(sigma, 0.5), sigma)
    images = d + torch.arange(-3, 4, dtype=x.dtype, device=x.device)
    weights = torch.softmax(-(images**2) / (2 * narrow_sigma**2), dim=-1)
    narrow = -(weights * images).sum(-1, keepdim=True) / narrow_sigma**2

    wide_sigma = torch.where(wide, sigma, torch.full_like(sigma, 0.5))
    k = 2 * math.pi * torch.arange(1, 4, dtype=x.dtype, device=x.device)
    amplitude = 2 * torch.exp(-0.5 * (k * wide_sigma) ** 2)
    density = 1 + (amplitude * torch.cos(k * d)).sum(-1, keepdim=True)
    slope = -(amplitude * k * torch.sin(k * d)).sum(-1, keepdim=True)

    return torch.where(wide, slope / density, narrow).squeeze(-1)
