import math

import torch

from agedi.models.conditionings import TimeConditioning


class MatterGenTimeConditioning(TimeConditioning):
    """MatterGen's encoding of the time: sines and cosines of many frequencies.

    Parameters
    ----------
    output_dim : int
        Size of the encoding, an even number.
    """

    def __init__(self, output_dim: int = 512, **kwargs) -> None:
        """Initialise the encoding."""
        super().__init__(output_dim=output_dim, **kwargs)
        rate = -math.log(10000.0) / output_dim
        self.register_buffer(
            "frequencies",
            torch.exp(torch.arange(0, output_dim, 2) * rate),
            persistent=False,
        )

    def get_conditioning(self, t: torch.Tensor) -> torch.Tensor:
        """Encode times ``(n_nodes, 1)`` as ``(n_nodes, output_dim, 1)``."""
        phase = t * self.frequencies
        return torch.stack([phase.sin(), phase.cos()], dim=-1).flatten(1).unsqueeze(-1)
