import math
from typing import Dict

import torch

from .base import Conditioning


class TimeConditioning(Conditioning):
    """Condition the model on the time t.

    Parameters
    ----------
    t : torch.Tensor
        Time tensor of shape (Nodes, 1).

    """
    def __init__(self, input_dim: int = 1, output_dim: int = 2, **kwargs) -> None:
        """Initialize the TimeConditioning class.

        Parameters
        ----------
        input_dim : int, optional
            Dimension of the time input. Defaults to 1.
        output_dim : int, optional
            Dimension of the sinusoidal output (sin + cos). Defaults to 2.
        **kwargs
            Keyword arguments forwarded to :class:`~agedi.models.conditionings.base.Conditioning`.
        """
        kwargs.pop("property", None)
        kwargs.pop("probability", None)
        super().__init__(
            property="time",
            input_dim=input_dim,
            output_dim=output_dim,
            concatenation_type="scalar",
            probability= 1.0,
            **kwargs
        )
        
        self.omega = torch.pi

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this time conditioning module."""
        hparams = super().get_hparams()
        hparams.pop("property", None)
        return hparams

    def get_conditioning(self, t: torch.Tensor) -> torch.Tensor:
        """Get the conditioning tensor for the time t.

        ::math::
            \begin{align*}
            \mathbf{c} = \begin{bmatrix} \sin(\omega t) \\ \cos(\omega t) \end{bmatrix}
            \end{align*}

        Parameters
        ----------
        t : torch.Tensor
            Time tensor of shape (Nodes, 1).

        Returns
        -------
        torch.Tensor
            Conditioning tensor of shape (Nodes, 2).

        """
        c = torch.cat(
            (torch.sin(self.omega * t), torch.cos(self.omega * t)), dim=-1
        ).unsqueeze(-1)

        return c

    def get_empty_conditioning(self, n: int) -> torch.Tensor:
        """Get an empty conditioning tensor.

        Returns
        -------
        torch.Tensor
            Empty conditioning tensor of shape (1, 2).

        """
        return torch.zeros(n, self.output_dim, device=self.device)


    def forward(self, batch: "AtomsGraph", empty: bool=False) -> "AtomsGraph":
        """Forward method to get the conditioning from the input

        This ignores training and empty flags.

        Parameters
        ----------
        batch: AtomsGraph
            The input batch
        empty: bool
            If True, return an empty conditioning tensor

        Returns
        -------
        AtomsGraph
            The batch with the conditioning added to the representation
        
        """
        c = self.get_conditioning(batch[self.property])

        self.concatenate(batch, c)

        return batch


class SinusoidalTimeConditioning(TimeConditioning):
    r"""Condition the model on the time t, encoded at many frequencies.

    The encoding of transformers and DDPM: sines and cosines of
    :math:`s \, t \, \omega_k` with frequencies :math:`\omega_k` spaced
    geometrically from 1 down to about ``1 / max_period``.  Unlike the single pair
    of :class:`TimeConditioning`, it can tell nearby times apart.

    Parameters
    ----------
    output_dim : int, optional
        Size of the encoding, an even number.
    scale : float, optional
        Factor :math:`s` on the time, which runs from 0 to 1.  The default of 1000
        is that of DDPM, where times are step numbers.  MatterGen uses 1.
    max_period : float, optional
        Sets the lowest frequency.
    """

    def __init__(
        self,
        output_dim: int = 128,
        scale: float = 1000.0,
        max_period: float = 10000.0,
        **kwargs,
    ) -> None:
        """Initialise the encoding."""
        if output_dim < 2 or output_dim % 2:
            raise ValueError(f"output_dim must be a positive even number, got {output_dim}")
        super().__init__(output_dim=output_dim, **kwargs)
        self.scale = float(scale)
        self.max_period = float(max_period)
        k = torch.arange(output_dim // 2)
        frequencies = torch.exp(-math.log(max_period) * 2 * k / output_dim)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this time conditioning module."""
        return {
            **super().get_hparams(),
            "scale": self.scale,
            "max_period": self.max_period,
        }

    def get_conditioning(self, t: torch.Tensor) -> torch.Tensor:
        """Encode times ``(n_nodes, 1)`` as ``(n_nodes, output_dim, 1)``."""
        angles = self._angles(t)
        return torch.cat([angles.sin(), angles.cos()], dim=-1).unsqueeze(-1)

    def _angles(self, t: torch.Tensor) -> torch.Tensor:
        """Phase of every frequency, shape ``(n_nodes, output_dim / 2)``."""
        return self.scale * t * self.frequencies.to(t.dtype)
