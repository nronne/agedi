import torch

from agedi.models.conditionings import SinusoidalTimeConditioning


class MatterGenTimeConditioning(SinusoidalTimeConditioning):
    """MatterGen's encoding of the time.

    The same numbers as :class:`~agedi.models.conditionings.SinusoidalTimeConditioning`
    with ``scale=1``, but with sines and cosines alternating, which is the order that
    the published weights expect.

    Parameters
    ----------
    output_dim : int
        Size of the encoding, an even number.
    scale : float
        Factor on the time.
    """

    def __init__(self, output_dim: int = 512, scale: float = 1.0, **kwargs) -> None:
        """Initialise the encoding."""
        super().__init__(output_dim=output_dim, scale=scale, **kwargs)

    def get_conditioning(self, t: torch.Tensor) -> torch.Tensor:
        """Encode times ``(n_nodes, 1)`` as ``(n_nodes, output_dim, 1)``."""
        angles = self._angles(t)
        return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1).unsqueeze(-1)
