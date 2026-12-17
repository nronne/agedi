"""The log-linear masking schedule, used by the ``Types`` noiser and by MatterGen."""

import torch


def log_linear_total_noise(time: torch.Tensor, eps: float) -> torch.Tensor:
    r"""Total noise :math:`\sigma(t) = -\log(1 - (1 - \epsilon) t)`.

    An element is masked with probability :math:`1 - e^{-\sigma} = (1 - \epsilon) t`.

    Parameters
    ----------
    time : torch.Tensor
        Diffusion time between 0 and 1.
    eps : float
        Fraction of the elements that is still unmasked at t=1.
    """
    return -torch.log1p(-(1 - eps) * time)
