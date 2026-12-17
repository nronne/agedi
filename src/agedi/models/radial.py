"""Radial basis functions shared by the backbones and heads written in PyTorch."""

import torch
import torch.nn as nn


class PolynomialEnvelope(nn.Module):
    """Polynomial that goes smoothly to zero at the cutoff."""

    def __init__(self, cutoff: float, exponent: int = 5) -> None:
        """Initialise the envelope for *cutoff* in Å."""
        super().__init__()
        self.p = exponent
        self.a = -(self.p + 1) * (self.p + 2) / 2
        self.b = self.p * (self.p + 2)
        self.c = -self.p * (self.p + 1) / 2
        self.register_buffer("cutoff", torch.tensor([float(cutoff)]))

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        """Return the envelope at *distance*."""
        x = distance / self.cutoff
        value = (
            1
            + self.a * x**self.p
            + self.b * x ** (self.p + 1)
            + self.c * x ** (self.p + 2)
        )
        return torch.where(x < 1, value, torch.zeros_like(x))


class RadialBasis(nn.Module):
    """Gaussians on ``[0, cutoff]`` times the envelope."""

    def __init__(self, n_rbf: int, envelope: PolynomialEnvelope) -> None:
        """Initialise *n_rbf* equidistant Gaussians."""
        super().__init__()
        self.envelope = envelope
        centers = torch.linspace(0, 1, n_rbf)
        self.register_buffer("centers", centers)
        self.coeff = -0.5 * (n_rbf - 1) ** 2 if n_rbf > 1 else -0.5

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        """Expand *distance* of shape ``(n,)`` to ``(n, n_rbf)``."""
        x = (distance / self.envelope.cutoff).unsqueeze(-1) - self.centers
        return self.envelope(distance).unsqueeze(-1) * torch.exp(self.coeff * x**2)
