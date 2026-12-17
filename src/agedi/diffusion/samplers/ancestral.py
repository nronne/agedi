"""Ancestral sampler — one score call per reverse step."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .base import Sampler

if TYPE_CHECKING:
    from agedi.data import AtomsGraph


class AncestralSampler(Sampler):
    """Ancestral sampling, the predictor of DDPM, D3PM and MatterGen.

    Every step estimates the clean structure from the score and samples the state at
    ``t - dt`` given that estimate and the current state.  The noise schedule enters
    through its values at both times rather than its slope at ``t``, so unlike for
    Euler-Maruyama the noise level stays right however large the step.

    The update is that of :meth:`~agedi.diffusion.noisers.Noiser.ancestral_step` of
    every noiser.  MatterGen combines it with Langevin correctors, which are not part
    of this sampler.

    Parameters
    ----------
    score_fn : callable
        Score-model forward function.
    noisers : list of Noiser
        Noisers in forward order.
    """

    def step(
        self,
        batch: "AtomsGraph",
        dt: torch.Tensor,
        last: bool,
    ) -> "AtomsGraph":
        """Ancestral step from ``t`` to ``t - dt``."""
        batch = self.score_fn(batch)
        for noiser in self.noisers[::-1]:
            batch = noiser.ancestral_step(batch, dt, last=last)
        batch.wrap_positions()
        self._check_finite(batch, "ancestral sampling step")
        batch.update_graph()
        return batch
