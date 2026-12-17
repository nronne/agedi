"""Ancestral sampler, optionally with the Langevin corrector of MatterGen."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List

import torch

from .base import Sampler

if TYPE_CHECKING:
    from agedi.data import AtomsGraph
    from agedi.diffusion.noisers import Noiser


class AncestralSampler(Sampler):
    """Ancestral sampling, the predictor of DDPM, D3PM and MatterGen.

    Every step estimates the clean structure from the score and samples the state at
    ``t - dt`` given that estimate and the current state.  The noise schedule enters
    through its values at both times rather than its slope at ``t``, so unlike for
    Euler-Maruyama the noise level stays right however large the step.

    The update is that of :meth:`~agedi.diffusion.noisers.Noiser.ancestral_step` of
    every noiser.

    With ``corrector_steps``, every step first takes that many Langevin steps at the
    current time (:meth:`~agedi.diffusion.noisers.Noiser.langevin_correction`), each
    with a score call of its own.  They apply to positions and cell; the elements have
    no corrector.  One corrector step with the default ratios, 1000 steps and
    ``eps=1e-3`` are MatterGen's settings.

    Parameters
    ----------
    score_fn : callable
        Score-model forward function.
    noisers : list of Noiser
        Noisers in forward order.
    corrector_steps : int, optional
        Number of Langevin steps before every ancestral step.
    snr_positions, snr_cell : float, optional
        Signal-to-noise ratio of the corrector for positions, Cartesian or fractional,
        and for the cell.  Larger values take larger steps.
    max_step_size : float, optional
        Upper limit of the factor on the score in a corrector step.
    """

    def __init__(
        self,
        score_fn: Callable[["AtomsGraph"], "AtomsGraph"],
        noisers: List["Noiser"],
        corrector_steps: int = 0,
        snr_positions: float = 0.4,
        snr_cell: float = 0.2,
        max_step_size: float = 1e6,
    ) -> None:
        super().__init__(score_fn, noisers)
        if corrector_steps < 0 or snr_positions < 0 or snr_cell < 0:
            raise ValueError("corrector_steps and the snr values must not be negative.")
        self.corrector_steps = corrector_steps
        self.snr = {"pos": snr_positions, "frac": snr_positions, "cell": snr_cell}
        self.max_step_size = max_step_size

    def step(
        self,
        batch: "AtomsGraph",
        dt: torch.Tensor,
        last: bool,
    ) -> "AtomsGraph":
        """Corrector steps at ``t``, then an ancestral step from ``t`` to ``t - dt``."""
        self._reset_pending()
        for _ in range(self.corrector_steps):
            batch = self.score_fn(batch)
            for noiser in self.noisers[::-1]:
                if noiser.key in self.snr:
                    batch = noiser.langevin_correction(
                        batch, dt, self.snr[noiser.key], self.max_step_size
                    )
            batch.wrap_positions()
            self._check_finite(batch, "Langevin corrector step")
            batch.update_graph()
            self._capture_frame(batch)

        batch = self.score_fn(batch)
        for noiser in self.noisers[::-1]:
            batch = noiser.ancestral_step(batch, dt, last=last)
        batch.wrap_positions()
        self._check_finite(batch, "ancestral sampling step")
        batch.update_graph()
        return batch
