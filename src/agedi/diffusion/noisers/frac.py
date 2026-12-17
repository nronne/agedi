from typing import Dict, Optional

import torch

from agedi.data import AtomsGraph
from agedi.diffusion.distributions import Distribution, Normal
from agedi.diffusion.distributions.wrapped import (
    UniformTorus,
    wrap_unit,
    wrapped_normal_score,
)
from agedi.diffusion.noisers.pos import PositionsNoiser
from agedi.diffusion.sdes import SDE, VE
from agedi.diffusion.sdes.noise_schedules import Exponential


class FractionalPositions(PositionsNoiser):
    r"""Diffusion of fractional coordinates on the unit torus.

    Follows MatterGen (Zeni et al., Nature 2025).  The forward kernel is a
    wrapped normal around the clean coordinates with

    .. math::
        \sigma_t(n) = \sigma_{min} (\sigma_{max}/\sigma_{min})^t \, n^{-1/3}

    for a structure of *n* atoms (less :math:`\sigma_{min}^2` in the variance,
    so that the noise vanishes at t=0), so that the noise in Å does not grow with
    the size of the cell.  The prior is uniform.

    Because the coordinates do not refer to the cell, this noiser can be
    combined with :class:`~agedi.diffusion.noisers.Cell`.

    The network output ``frac_score`` is the score times ``-sigma``, the
    wrapped counterpart of predicting the added unit noise.  This is the only
    parameterization, so ``prediction_type``, ``loss_weighting`` and the
    ``"ddpm"`` step of :class:`PositionsNoiser` do not apply.

    All three directions are treated as periodic; structures must have
    ``pbc=True`` throughout.  For 2D materials, include enough vacuum that
    periodic images do not see each other.

    Parameters
    ----------
    sde : SDE, optional
        A variance-exploding SDE.  Defaults to a geometric schedule from 0.01
        to 5, MatterGen's values.
    distribution : Distribution, optional
        Noise distribution before wrapping.
    prior : Distribution, optional
        Prior of the fractional coordinates.
    loss_scaling : float, optional
        Weight of this loss.  0.3, with 1 for the cell and 0.05 for the
        elements, approximates MatterGen's balance.
    """

    _key = "frac"
    fixed_parameterization = True

    def __init__(
        self,
        sde: Optional[SDE] = None,
        distribution: Optional[Distribution] = None,
        prior: Optional[Distribution] = None,
        loss_scaling: float = 0.1,
        **kwargs,
    ) -> None:
        if sde is None:
            sde = VE(sigma_min=0.01, sigma_max=5.0, noise_schedule=Exponential)
        if not isinstance(sde, VE):
            raise ValueError(
                "FractionalPositions needs a variance-exploding SDE: the drift "
                "of other SDEs is not periodic in the fractional coordinates."
            )
        super().__init__(
            sde=sde,
            distribution=distribution if distribution is not None else Normal(),
            prior=prior if prior is not None else UniformTorus(),
            prediction_type="epsilon",
            loss_scaling=loss_scaling,
            **kwargs,
        )

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this noiser."""
        hparams = super().get_hparams()
        for name in ("loss_weighting", "prediction_type", "denoising_step"):
            hparams.pop(name)
        return hparams

    @property
    def modality(self) -> str:
        """Fractional coordinates describe the positions."""
        return "pos"

    def _template_prior(self, template: AtomsGraph) -> torch.Tensor:
        """Draw Cartesian positions for all atoms of a template."""
        return template.frac_to_pos(super()._template_prior(template))

    @staticmethod
    def _atom_scale(batch: AtomsGraph) -> torch.Tensor:
        """Per-atom factor ``n^(-1/3)``, shape ``(n_atoms, 1)``."""
        n = batch.n_atoms.view(-1)
        return torch.repeat_interleave(n, n).to(batch.pos.dtype).pow(-1 / 3).view(-1, 1)

    def _sigma(self, batch: AtomsGraph, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(self.sde.var(t)) * self._atom_scale(batch)

    @staticmethod
    def _nonzero(sigma: torch.Tensor) -> torch.Tensor:
        """Replace zeros, which occur at t=0, so that *sigma* can divide."""
        return torch.where(sigma > 0, sigma, torch.ones_like(sigma))

    @staticmethod
    def _check(batch: AtomsGraph) -> None:
        if not batch.pbc.all():
            raise ValueError(
                "FractionalPositions treats all directions as periodic, but "
                "the structures have pbc=False in some. Set pbc=True, with "
                "enough vacuum along non-periodic directions."
            )
        if batch.confinement is not None:
            raise ValueError("FractionalPositions does not support confinement.")

    def _noise(self, batch: AtomsGraph) -> AtomsGraph:
        """Noise the coordinates; the training target goes to ``frac_noise``."""
        self._check(batch)
        clean = batch.frac.clone()
        sigma = self._nonzero(self._sigma(batch, batch.time))

        batch.frac = self.forward_marginal(batch, clean)
        noise = -sigma * wrapped_normal_score(batch.frac, clean, sigma)
        batch.add_batch_attr(
            "frac_noise", batch.apply_mask(noise, key=self.key), type="node"
        )
        return batch

    def _score(self, batch: AtomsGraph) -> torch.Tensor:
        """Return the score of the fractional coordinates from the network output."""
        epsilon = batch["frac_score"]
        epsilon = torch.where(torch.isnan(epsilon), torch.zeros_like(epsilon), epsilon)
        return -epsilon / self._nonzero(self._sigma(batch, batch.time))

    def _step(
        self, batch: AtomsGraph, delta_t: torch.Tensor, score_weight: float, noise: bool
    ) -> AtomsGraph:
        """Reverse step with ``score_weight * g^2 * score`` as drift."""
        score = self._score(batch)
        g = self.sde.diffusion(batch.time) * self._atom_scale(batch)

        frac = batch.frac + delta_t * score_weight * g**2 * score
        if noise:
            w = self.distribution.get_callable(batch)
            frac = w(frac, (torch.sqrt(delta_t) * g).expand_as(frac))
        batch.frac = wrap_unit(frac)
        return batch

    def _denoise(
        self, batch: AtomsGraph, delta_t: torch.Tensor, last: bool
    ) -> AtomsGraph:
        """Euler-Maruyama step of the reverse SDE; no noise on the last step."""
        return self._step(batch, delta_t, 1.0, noise=not last)

    def ancestral_step(
        self, batch: AtomsGraph, delta_t: torch.Tensor, last: bool
    ) -> AtomsGraph:
        """Ancestral step of the unwrapped process, wrapped back, as in MatterGen."""
        t, scale = batch.time, self._atom_scale(batch)
        # The process is the SDE in coordinates divided by scale.
        mean, std = self.sde.reverse_transition(
            batch.frac, scale**2 * self._score(batch), t, self._earlier_time(t, delta_t)
        )
        if not last:
            w = self.distribution.get_callable(batch)
            mean = w(mean, (scale * std).expand_as(mean))
        batch.frac = wrap_unit(mean)
        return batch

    def _after_correction(self, batch: AtomsGraph, x: torch.Tensor) -> torch.Tensor:
        """Wrap corrected coordinates to the unit cell."""
        return wrap_unit(x)

    def probability_flow_step(
        self, batch: AtomsGraph, delta_t: torch.Tensor
    ) -> AtomsGraph:
        """Euler step of the probability-flow ODE."""
        return self._step(batch, delta_t, 0.5, noise=False)

    def _loss(self, batch: AtomsGraph) -> torch.Tensor:
        """Squared error of the predicted noise, summed over xyz, per atom."""
        prediction = batch.apply_mask(batch["frac_score"], key=self.key)
        return ((prediction - batch["frac_noise"]) ** 2).sum(-1).mean()

    def forward_marginal(self, batch: AtomsGraph, ref: torch.Tensor) -> torch.Tensor:
        """Sample the wrapped normal ``q(frac_t | frac_0=ref)``."""
        w = self.distribution.get_callable(batch)
        return wrap_unit(w(ref, self._sigma(batch, batch.time).expand_as(ref)))

    def renoise(
        self,
        batch: AtomsGraph,
        current: torch.Tensor,
        t_from: torch.Tensor,
        t_to: torch.Tensor,
    ) -> torch.Tensor:
        """Forward step of the wrapped SDE from ``t_from`` to ``t_to``."""
        var = torch.clamp(self.sde.var(t_to) - self.sde.var(t_from), min=0.0)
        w = self.distribution.get_callable(batch)
        std = torch.sqrt(var) * self._atom_scale(batch)
        return wrap_unit(w(current, std.expand_as(current)))
