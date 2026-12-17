from abc import ABC, abstractmethod
from typing import Callable, Dict, Tuple
import torch


class SDE(ABC):
    """SDE base class"""
    def __init__(self):
        """Initializes the SDE."""
        super().__init__()

    def get_hparams(self) -> Dict:
        """Return hyperparameters sufficient to reconstruct this SDE.

        Returns a dictionary with a ``_target_`` key (the fully-qualified class
        name).  Subclasses should call ``super().get_hparams()`` and merge in
        their own constructor parameters.

        Returns
        -------
        dict
            Hyperparameter dictionary.
        """
        return {"_target_": f"{type(self).__module__}.{type(self).__qualname__}"}

    @abstractmethod
    def drift(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Drift term of the SDE.

        Must be implemented by subclass.

        Defines the drift term of the SDE:
        .. math::
            f(x, t) = ...

        Parameters
        ----------
        x: torch.Tensor
            The positions of the atoms.
        t: torch.Tensor
            The time at which to calculate the drift term.

        Returns
        -------
        drift: torch.Tensor
            The drift term of the SDE.

        """
        pass

    @abstractmethod
    def diffusion(self, t: torch.Tensor) -> torch.Tensor:
        """Diffusion term of the SDE.

        Must be implemented by subclass.

        Defines the diffusion term of the SDE:
        .. math::
            g(t) = ...

        Parameters
        ----------
        t: torch.Tensor
            The time at which to calculate the diffusion term.

        Returns
        -------
        diffusion: torch.Tensor
            The diffusion term of the SDE.

        """
        pass

    @abstractmethod
    def mean(self, t: torch.Tensor) -> torch.Tensor:
        """Mean of the SDE.

        Must be implemented by subclass.

        Calculates the mean of transition kernel at time t:
        .. math::
            \mu_t = ...

        Parameters
        ----------
        t: torch.Tensor
            The time at which to calculate the mean.

        Returns
        -------
        mean: torch.Tensor
            The mean of the diffusion process.

        """
        pass

    @abstractmethod
    def var(self, t: torch.Tensor) -> torch.Tensor:
        """Variance of the SDE.

        Must be implemented by subclass.

        Calculates the variance of transition kernel at time t:
        .. math::
            \sigma_t^2 = ...

        Parameters
        ----------
        t: torch.Tensor
            The time at which to calculate the variance.

        Returns
        -------
        var: torch.Tensor
            The variance of the diffusion process.

        """
        pass

    def transition_kernel(
        self, x: torch.Tensor, t: torch.Tensor, w: Callable
    ) -> torch.Tensor:
        """Transition kernel of the SDE.

        Calculates the transition kernel of the diffusion process:
        .. math::

        p(\mathbf{x}_t | \mathbf{x}_0) = \mu_t \mathbf{x} + \sigma_t \mathbf{w},
                with :math:`\mathbf{w} \sim N(0,1)`.

        Parameters
        ----------
        x: torch.Tensor
            The positions of the atoms.
        w: torch.Tensor
            The noise term.
        t: torch.Tensor
            The time at which to calculate the transition kernel.

        Returns
        -------
        transition_kernel: torch.Tensor
            The transition kernel of the diffusion process.

        """
        mean = self.mean(t) * x
        sigma = torch.sqrt(self.var(t))
        x_t = w(mean, sigma)  # mean*x + sigma*w
        return x_t

    def noise(
        self, x0: torch.Tensor, xt: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Noise term of the SDE.

        Calculates the noise term of the SDE:
        .. math::
        \mathbf{w} = \frac{\mathbf{x}_t - \mu_t \mathbf{x}_0}{\sigma_t}

        Parameters
        ----------
        x0: torch.Tensor
            x at time 0.
        xt: torch.Tensor
            x at time t.
        t: torch.Tensor
            The time at which to calculate the noise term.

        Returns
        -------
        noise: torch.Tensor
            The noise term of the diffusion process.

        """
        return (xt - self.mean(t) * x0) / torch.sqrt(self.var(t))

    def forward_transition(
        self,
        x: torch.Tensor,
        t_from: torch.Tensor,
        t_to: torch.Tensor,
        w: Callable,
    ) -> torch.Tensor:
        """Forward transition kernel between two arbitrary times.

        Calculates :math:`p(\mathbf{x}_{t_{to}} \mid \mathbf{x}_{t_{from}})` for
        ``t_to >= t_from``, i.e. the Markov forward step of the SDE starting
        from an already-noised state rather than from :math:`t=0`.  Used for
        the RePaint-style "jump back" resampling step in inpainting, where a
        partially denoised state at ``t_from`` is re-noised up to ``t_to``.

        For any SDE of the affine form
        :math:`\mathbf{x}_t = \mu(t)\mathbf{x}_0 + \sigma(t)\mathbf{z}`
        (true of both :class:`~agedi.diffusion.sdes.VE` and
        :class:`~agedi.diffusion.sdes.VP`), the transition between two times
        is itself Gaussian with

        .. math::
            a = \mu(t_{to}) / \mu(t_{from}), \qquad
            s^2 = \sigma^2(t_{to}) - a^2 \sigma^2(t_{from})

        Parameters
        ----------
        x: torch.Tensor
            The state at time ``t_from``.
        t_from: torch.Tensor
            The starting time.
        t_to: torch.Tensor
            The target time (``t_to >= t_from``).
        w: Callable
            Callable sampling from the noise distribution, taking ``(mean, std)``.

        Returns
        -------
        torch.Tensor
            A sample of the state at time ``t_to``.

        """
        a = self.mean(t_to) / self.mean(t_from)
        var = self.var(t_to) - a**2 * self.var(t_from)
        sigma = torch.sqrt(torch.clamp(var, min=0.0))
        return w(a * x, sigma)

    def signal_ratio(self, t: torch.Tensor, t_earlier: torch.Tensor) -> torch.Tensor:
        """Squared ratio of the means at *t* and *t_earlier*, DDPM's alpha."""
        return (self.mean(t) / self.mean(t_earlier)) ** 2

    def reverse_transition(
        self,
        x: torch.Tensor,
        score: torch.Tensor,
        t_from: torch.Tensor,
        t_to: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Mean and standard deviation of an ancestral step back in time.

        The score gives an estimate of the clean state,
        :math:`\hat x_0 = (x_t + \sigma_t^2 s) / \mu_t`.  The step samples
        :math:`q(x_{t_{to}} \mid x_{t_{from}}, \hat x_0)`, which is exact for any step
        size if the estimate is (Ho et al. 2020, eq. 7, and Song et al. 2021,
        eq. 47):

        .. math::
            a = \mu_{from} / \mu_{to}, \qquad
            v = \sigma_{from}^2 - a^2 \sigma_{to}^2, \qquad
            \text{mean} = (x + v s) / a, \qquad
            \text{std} = \sqrt{v} \, \sigma_{to} / \sigma_{from}

        Parameters
        ----------
        x : torch.Tensor
            The state at time ``t_from``.
        score : torch.Tensor
            The score :math:`\nabla_x \log p(x)` at ``t_from``.
        t_from, t_to : torch.Tensor
            The current time and the earlier one to step to.

        Returns
        -------
        mean, std : torch.Tensor
            Of the normal distribution of the state at ``t_to``.  The standard
            deviation has the shape of the times.
        """
        var_from, var_to = self.var(t_from), self.var(t_to)
        # Schedules that destroy all signal at t=1 would give 1 / 0.
        a = torch.clamp(self.mean(t_from) / self.mean(t_to), min=1e-3)
        v = torch.clamp(var_from - a**2 * var_to, min=0.0)
        # At t=0, where frozen atoms are, the variance and with it v vanish.
        ratio = var_to / torch.where(var_from > 0, var_from, torch.ones_like(var_from))
        return (x + v * score) / a, torch.sqrt(v * torch.clamp(ratio, min=0.0))
