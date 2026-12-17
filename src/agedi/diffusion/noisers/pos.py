import math
import torch

from typing import Dict, Optional
from agedi.data import AtomsGraph
from agedi.diffusion.noisers import Noiser
from agedi.diffusion.sdes import SDE, VE, VP
from agedi.diffusion.distributions import (
    Distribution,
    Normal,
    TruncatedNormal,
    StandardNormal,
    ZeroComNormal,
    ZeroComStandardNormal,
    UniformCell,
    UniformCellConfined,
)
from agedi.utils import OFFSET_LIST


class PositionsNoiser(Noiser):
    """Implements noising of atoms positions in Cartesian coordinates.

    Parameters
    ----------
    sde_class : SDE
        The class of the SDE to be used for the noising.
    sde_kwargs : Dict
        The keyword arguments to be passed to the SDE class.
    distribution : Distribution
        The distribution to be used for the noise.
    prior : Distribution
        The prior distribution to be used for the noise.
    sde : SDE, optional
        An already-instantiated SDE object.  When provided, *sde_class* and
        *sde_kwargs* are ignored.  Useful for reconstructing a noiser from
        saved hyperparameters.
    key : str
        The key to be used for the noising.
    **kwargs
        Additional keyword arguments to be passed to the Noiser class.

    Returns
    -------
    Noiser
        The noiser for the atoms positions in Cartesian coordinates.

    """

    _key = "pos"

    def __init__(
        self,
        sde_class: SDE = VE,
        sde_kwargs: Optional[Dict] = None,
        distribution: Distribution = Normal(),
        prior: Distribution = UniformCell(),
        sde: Optional[SDE] = None,
        loss_weighting: str = "uniform",
        prediction_type: str = "score",
        denoising_step: str = "em",
        sampler: Optional[str] = None,
        **kwargs
    ) -> None:
        """Initialize the positions noiser.

        Parameters
        ----------
        sde_class : SDE, optional
            Class of the SDE to use.  Defaults to :class:`~agedi.diffusion.sdes.VE`.
            Ignored when *sde* is provided.
        sde_kwargs : dict, optional
            Keyword arguments forwarded to *sde_class*.
            Ignored when *sde* is provided.
        distribution : Distribution, optional
            Noise distribution used during noising and denoising.
            Defaults to :class:`~agedi.diffusion.distributions.Normal`.
        prior : Distribution, optional
            Prior distribution used to sample starting positions.
            Defaults to :class:`~agedi.diffusion.distributions.UniformCell`.
        sde : SDE, optional
            Pre-instantiated SDE object.  When provided, *sde_class* and
            *sde_kwargs* are ignored.
        loss_weighting : str, optional
            Loss weighting strategy.  ``"uniform"`` weights all noise levels
            equally.  ``"min_snr"`` caps the per-sample weight at
            ``min(SNR, 5)`` following Hang et al. (ICCV 2023, arXiv:2303.09556).
            Defaults to ``"uniform"``.
        prediction_type : str, optional
            Parameterization used for both training and sampling.

            * ``"score"`` (default) – the network predicts a quantity
              proportional to the score.  Loss: ``‖ε + r_score·var‖²``.
              Works well for VE-SDE but the training gradient at small *t*
              is attenuated by ``var(t)`` for VP-SDE, which can prevent
              learning fine-scale corrections.

            * ``"epsilon"`` – the network predicts the normalised noise
              ``ε = (x_t − μ(t)·x_0) / √var(t)`` directly.
              Loss: ``‖r_score − ε‖²``.  Gradient magnitude is uniform
              across all noise levels (no ``var`` weighting), which is
              essential for VP-SDE.  During denoising the score is
              recovered as ``s = −r_score / √var(t)`` before applying the
              Euler–Maruyama step.  This is the DDPM / molecule-EDM
              parameterization and the recommended choice with VP-SDE.
        denoising_step : str, optional
            Per-step denoising formula used during sampling.  Applies to both
            ``prediction_type`` settings but has the most impact with VP:

            * ``"em"`` (default) – Euler–Maruyama.  All existing models
              use this; default preserves backward compatibility.

            * ``"ddpm"`` – DDPM posterior-mean step (Ho et al., NeurIPS
              2020).  Only valid with ``prediction_type="epsilon"``.
              Instead of the EM SDE update, each step uses:

              .. math::

                  \\mathbf{x}_{t-\\Delta t} =
                      \\frac{\\mathbf{x}_t -
                             \\frac{\\beta(t)\\Delta t}{\\sqrt{\\mathrm{var}(t)}}
                             \\boldsymbol{\\varepsilon}_\\theta}{\\sqrt{1 - \\beta(t)\\Delta t}}
                      + \\sigma_t\\,\\mathbf{z}

              The denominator ``√(1−β·Δt)`` cancels the per-step
              amplification that makes the EM update unstable for large
              ``beta_max``, at the cost of being restricted to VP-SDE.
        sampler : str, optional
            Deprecated alias for *denoising_step*.  Accepted to load
            checkpoints saved before the rename.
        **kwargs
            Additional keyword arguments forwarded to :class:`~agedi.diffusion.noisers.Noiser`.
        """
        # Accept legacy `sampler` kwarg from old checkpoints.
        if sampler is not None:
            denoising_step = sampler

        super().__init__(distribution, prior, **kwargs)
        if loss_weighting not in ("uniform", "min_snr"):
            raise ValueError(
                f"loss_weighting must be 'uniform' or 'min_snr', got {loss_weighting!r}"
            )
        if prediction_type not in ("score", "epsilon"):
            raise ValueError(
                f"prediction_type must be 'score' or 'epsilon', got {prediction_type!r}"
            )
        if denoising_step not in ("em", "ddpm"):
            raise ValueError(
                f"denoising_step must be 'em' or 'ddpm', got {denoising_step!r}"
            )
        if denoising_step == "ddpm" and prediction_type != "epsilon":
            raise ValueError(
                "denoising_step='ddpm' requires prediction_type='epsilon'"
            )
        self.loss_weighting = loss_weighting
        self.prediction_type = prediction_type
        self.sampler = denoising_step  # internal attribute kept as .sampler
        if sde is not None:
            self.sde = sde
        else:
            if sde_kwargs is None:
                sde_kwargs = {}
            self.sde = sde_class(**sde_kwargs)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this positions noiser."""
        return {
            **super().get_hparams(),
            "sde": self.sde.get_hparams(),
            "loss_weighting": self.loss_weighting,
            "prediction_type": self.prediction_type,
            "denoising_step": self.sampler,
        }

    def _noise(self, batch: AtomsGraph) -> AtomsGraph:
        """Initializes the noise for the positions noiser.

        Added noise is stored in the self.key+"_noise", which by default is
        "positions_noise".

        Parameters
        ----------
        batch: AtomsGraph
            The atomistic structure (or batch hereof) to be noised.

        Returns
        -------
        AtomsGraph
            The noised atomistic structure (or bach hereof).

        """
        r = batch[self.key]
        t = batch.time

        w = self.distribution.get_callable(batch)
        setattr(batch, self.key, self.sde.transition_kernel(r, t, w))
        batch[self.key + "_noise"] = batch.apply_mask(
            self.sde.noise(r, batch.pos, t), key=self.key
        )

        return batch

    def _denoise(self, batch: AtomsGraph, delta_t: float, last: bool) -> AtomsGraph:
        """Denoises the positions of the atomistic structure.

        The denoising follows the Euler-Maruyama scheme.
        ::math::
        R_i+1 = R_i +
                \Delta t (f(R_i, t) + g(t)**2 * s(R_i, t)) +
                \sqrt{\Delta t} g(t) * w

        The used score is expected to be stored in the self.key+"_score",
        which by default is "pos_score".

        Parameters
        ----------
        batch: AtomsGraph
            The atomistic structure (or batch hereof) to be denoised.
        delta_t: float
            The time step for the denoising.
        last: bool
            If the denoising is the last step of the denoising.

        Returns
        -------
        AtomsGraph
            The denoised atomistic structure (or bach hereof).

        """
        r = batch[self.key]
        r_score = batch[self.key + "_score"]

        # Zero out NaN scores unconditionally with a tensor op to avoid the
        # data-dependent ``if nan_mask.any():`` guard that causes torch.compile
        # to recompile every time the NaN pattern changes.
        r_score = torch.where(torch.isnan(r_score), torch.zeros_like(r_score), r_score)

        t = batch.time

        # Frozen atoms sit at t=0, where var(t) can vanish.  They are restored
        # after the step, but a division by zero here would reach the mobile
        # atoms through distributions that couple a graph's atoms (zero-COM).
        sigma = torch.sqrt(self.sde.var(t))
        sigma = torch.where(sigma > 0, sigma, torch.ones_like(sigma))
        epsilon_pred = r_score  # save raw network output before any conversion

        if self.prediction_type == "epsilon" and self.sampler != "ddpm":
            # EM path: convert ε → score for the standard EM update.
            #   score = −ε / √var(t)   →   g²·score = g²·(−ε / √var)
            r_score = -r_score / sigma

        drift = self.sde.drift(r, t)
        diffusion = self.sde.diffusion(t)

        w = self.distribution.get_callable(batch)

        if self.sampler == "ddpm":
            # DDPM posterior-mean update (Ho et al., NeurIPS 2020).
            # μ = (x_t − β·Δt / √var · ε_pred) / √(1 − β·Δt)
            # The denominator cancels the per-step amplification that makes
            # the EM update unstable for large beta_max in VP-SDE.
            beta_dt = diffusion ** 2 * delta_t          # β(t)·Δt  (> 0)
            denom = torch.sqrt(1.0 - beta_dt)           # √(1 − β·Δt)
            ddpm_mean = (r - beta_dt / sigma * epsilon_pred) / denom
            if last:
                new_pos = ddpm_mean
            else:
                # Posterior std ≈ √(β·Δt) to first order; use same distribution
                # as the EM path for consistency (zero-COM noise for molecules).
                new_pos = w(ddpm_mean, torch.sqrt(delta_t) * diffusion)
        elif last:
            new_pos = r + delta_t * (diffusion**2 * r_score - drift)
        else:
            new_pos = w(
                r + delta_t * (diffusion**2 * r_score - drift),  # mean
                torch.sqrt(delta_t) * diffusion,  # variance
            )
        setattr(batch, self.key, self._confine(batch, new_pos))

        return batch

    def ancestral_step(
        self, batch: AtomsGraph, delta_t: torch.Tensor, last: bool
    ) -> AtomsGraph:
        """Ancestral step, see :meth:`~agedi.diffusion.noisers.Noiser.ancestral_step`.

        Does not depend on ``denoising_step``.
        """
        t = batch.time
        mean, std = self.sde.reverse_transition(
            batch[self.key], self._score(batch), t, self._earlier_time(t, delta_t)
        )
        new_pos = mean if last else self.distribution.get_callable(batch)(mean, std)
        setattr(batch, self.key, self._confine(batch, new_pos))
        return batch

    def _score(self, batch: AtomsGraph) -> torch.Tensor:
        """Return the score of the positions from the network output."""
        output = batch[self.key + "_score"]
        output = torch.where(torch.isnan(output), torch.zeros_like(output), output)
        sigma = torch.sqrt(self.sde.var(batch.time))
        if self.prediction_type == "epsilon":
            return -output / torch.where(sigma > 0, sigma, torch.ones_like(sigma))
        # The loss |noise + var * output|^2 makes the output the score / sigma.
        return sigma * output

    def langevin_correction(
        self,
        batch: AtomsGraph,
        delta_t: torch.Tensor,
        snr: float,
        max_step_size: float = 1e6,
    ) -> AtomsGraph:
        """See :meth:`~agedi.diffusion.noisers.Noiser.langevin_correction`.

        Frozen atoms do not move and do not count towards the norms.
        """
        x = getattr(batch, self.key)
        mobile = ~batch.get_mask(self.key).view(-1, 1)
        score = self._score(batch) * mobile
        w = self.distribution.get_callable(batch)
        truncated = isinstance(self.distribution, TruncatedNormal)
        if truncated:
            noise = torch.randn_like(x) * mobile
        else:
            # Not plain normal noise for distributions that fix the center of mass.
            noise = w(torch.zeros_like(x), torch.ones_like(x)) * mobile

        def square(v: torch.Tensor) -> torch.Tensor:
            out = v.new_zeros(batch.n_atoms.numel())
            return out.index_add_(0, batch.batch, v.square().sum(-1))

        step = self._langevin_step_size(square(score), square(noise), snr, max_step_size)
        t = batch.time
        step = step * self.sde.signal_ratio(t, self._earlier_time(t, delta_t))
        mean, std = x + step * score, torch.sqrt(2 * step) * mobile
        x = w(mean, std) if truncated else mean + std * noise
        setattr(batch, self.key, self._after_correction(batch, x))
        return batch

    def _after_correction(self, batch: AtomsGraph, x: torch.Tensor) -> torch.Tensor:
        """Bring corrected coordinates back to their domain."""
        return self._confine(batch, x)

    def _confine(self, batch: AtomsGraph, new_pos: torch.Tensor) -> torch.Tensor:
        """Clamp mobile atoms to the confinement of their structure, if it has one."""
        if batch.confinement is not None:
            confinement = batch.confinement[batch.batch]  # (n_atoms, 2)
            mobile = ~batch.get_mask(self.key)
            new_pos = new_pos.clone()
            # Clamp on the full-size tensor then apply only to mobile atoms via
            # torch.where.  Avoids boolean-indexed clamp (variable-size tensor)
            # that Dynamo cannot trace.
            clamped_z = torch.clamp(
                new_pos[:, 2],
                min=confinement[:, 0],
                max=confinement[:, 1],
            )
            new_pos[:, 2] = torch.where(mobile, clamped_z, new_pos[:, 2])
        return new_pos

    def _loss(self, batch: AtomsGraph) -> torch.Tensor:
        """Compute the noiser loss.

        Computes the loss of the diffusion model for the positions noiser

        Expects the total added positions noise to be stored in the self.key+"_noise",
        which by default is "pos_noise" and the predicted score to be stored in the
        self.key+"_score", which by default is "pos_score".

        The loss is computed as
        ::math::
        L = \sum_i ||\sigma_t w_i + \sigma_t^2 s(R_i)||^2

        With the noise taking into account periodic boundary conditions.

        Parameters
        ----------
        batch: AtomsGraph
            The atomistic structure (or batch hereof) to be noised and denoised.

        Returns
        -------
        float
            The loss of the noised and denoised atomistic structure.

        """
        t = batch.time
        r_score = batch[self.key + "_score"]
        r_noise = batch[self.key + "_noise"]

        var = self.sde.var(t)

        r_score = batch.apply_mask(r_score, key=self.key)
        # r_noise = self.periodic_distance(batch.pos, r_noise, batch.cell, batch.batch)

        if self.loss_weighting == "min_snr":
            # Min-SNR-γ weighting (γ=5): caps per-sample weight at min(SNR, 5).
            # Balances loss contributions across noise levels and typically
            # accelerates convergence.  Hang et al., ICCV 2023, arXiv:2303.09556.
            # Note: min_snr is primarily useful with prediction_type="score".
            # With prediction_type="epsilon" the gradient is already uniform, so
            # "uniform" weighting is preferred.
            snr = 1.0 / var - 1.0
            lt = torch.minimum(snr, torch.tensor(5.0, device=snr.device))
        else:
            lt = 1.0

        if self.prediction_type == "epsilon":
            # The network predicts ε = (x_t − μ(t)·x_0) / √var(t).
            # Simple MSE — gradient magnitude is uniform across all noise levels
            # (no implicit var weighting), which is essential for VP-SDE.
            loss = torch.mean(
                lt * torch.sum((r_score - r_noise) ** 2, dim=-1, keepdim=True)
            )
        else:
            loss = torch.mean(
                lt * torch.sum((r_noise + r_score * var) ** 2, dim=-1, keepdim=True)
            )
        return loss

    def periodic_distance(
        self, X: torch.tensor, N: torch.tensor, cells: torch.tensor, idxs: torch.tensor
    ) -> torch.tensor:
        """Periodic distance computation.

        Takes X and N (noise) and computes the minimum distance between X and Y=X+N
        taking into account periodic boundary conditions.

        Parameters
        ----------
        X: torch.Tensor
            The positions (N, 3)
        N: torch.Tensor
            The noise (N, 3)
        cell: torch.Tensor
            The cell (3*K, 3)
        idxs: torch.Tensor
            The indices of atoms in graphs (N,)

        Returns
        -------
        dist: torch.Tensor
            The distance between X and Y=X+N

        """
        cells = cells.view(-1, 3, 3)
        cell_offsets = torch.matmul(
            torch.tensor(OFFSET_LIST, dtype=cells.dtype, device=cells.device), cells
        )  # m x 27 x 3
        cell_offsets = cell_offsets[idxs, :, :]  # 1 x 27 x 3

        Y = X + N
        Y = Y.unsqueeze(1)

        Y = Y + cell_offsets
        distances = torch.norm(X.unsqueeze(1) - Y, dim=2)

        argmin_distances = torch.argmin(distances, dim=1)
        Y = Y[torch.arange(Y.shape[0]), argmin_distances]
        min_N = Y - X

        return min_N


    def forward_marginal(self, batch: AtomsGraph, ref: torch.Tensor) -> torch.Tensor:
        """Sample ``q(pos_t | pos_0=ref)`` using the noiser's SDE transition kernel.

        See :meth:`~agedi.diffusion.noisers.Noiser.forward_marginal`.
        """
        t = batch.time
        w = self.distribution.get_callable(batch)
        return self.sde.transition_kernel(ref, t, w)

    def renoise(
        self,
        batch: AtomsGraph,
        current: torch.Tensor,
        t_from: torch.Tensor,
        t_to: torch.Tensor,
    ) -> torch.Tensor:
        """Forward step of the SDE from ``t_from`` to ``t_to``.

        See :meth:`~agedi.diffusion.noisers.Noiser.renoise`.
        """
        w = self.distribution.get_callable(batch)
        return self.sde.forward_transition(current, t_from, t_to, w)


class Positions(PositionsNoiser):
    """Positions noiser with :class:`~agedi.diffusion.distributions.ZeroComStandardNormal`
    prior and :class:`~agedi.diffusion.distributions.ZeroComNormal` noise distribution.

    This is the base positions noiser suited for gas-phase clusters or systems
    where positions are not constrained to a periodic unit cell.  The SDE can
    still be chosen freely via the *sde* parameter.  Subclasses can override the
    ``distribution`` and ``prior`` while still delegating to this class through
    ``super()``.

    When *prior* is not supplied, the prior scale is set automatically to
    ``sqrt(sde.var(t=1))`` — equal to ``sigma_max`` for a VE-SDE — so that
    the prior matches the forward-process marginal at T=1.

    Parameters
    ----------
    sde_class : SDE, optional
        Class of the SDE to use.  Defaults to :class:`~agedi.diffusion.sdes.VP`.
        Ignored when *sde* is provided.
    sde_kwargs : dict, optional
        Keyword arguments forwarded to *sde_class*.
        Ignored when *sde* is provided.
    sde : SDE, optional
        Pre-instantiated SDE object.  When provided *sde_class* and
        *sde_kwargs* are ignored.
    distribution : Distribution, optional
        Noise distribution.  Subclasses may supply a different default.
    prior : Distribution, optional
        Prior distribution.  When ``None`` (default), a
        :class:`~agedi.diffusion.distributions.ZeroComStandardNormal` with
        ``scale = sqrt(sde.var(t=1))`` is created automatically.
    **kwargs
        Additional keyword arguments forwarded to
        :class:`~agedi.diffusion.noisers.PositionsNoiser`.
    """

    def __init__(
        self,
        sde_class: SDE = VP,
        sde_kwargs: Optional[Dict] = None,
        sde: Optional[SDE] = None,
        distribution: Distribution = ZeroComNormal(),
        prior: Optional[Distribution] = None,
        **kwargs,
    ) -> None:
        # Build the SDE first so we can read sigma_max from it.
        if sde is not None:
            _sde = sde
        else:
            _sde = sde_class(**(sde_kwargs or {}))

        if prior is None:
            scale = math.sqrt(float(_sde.var(torch.tensor(1.0)).item()))
            prior = ZeroComStandardNormal(scale=scale)

        super().__init__(
            sde_class=sde_class,
            sde_kwargs=sde_kwargs,
            distribution=distribution,
            prior=prior,
            sde=_sde,
            **kwargs,
        )

class CellPositions(Positions):
    """Positions noiser with :class:`~agedi.diffusion.distributions.UniformCell` prior
    and :class:`~agedi.diffusion.distributions.Normal` noise distribution.

    Suited for periodic bulk or surface systems where atoms should be
    initialised uniformly within the unit cell.  Inherits from
    :class:`Positions`; the SDE can still be chosen freely.

    Parameters
    ----------
    sde_class : SDE, optional
        Class of the SDE to use.  Defaults to :class:`~agedi.diffusion.sdes.VE`.
        Ignored when *sde* is provided.
    sde_kwargs : dict, optional
        Keyword arguments forwarded to *sde_class*.
        Ignored when *sde* is provided.
    sde : SDE, optional
        Pre-instantiated SDE object.
    **kwargs
        Additional keyword arguments forwarded to
        :class:`~agedi.diffusion.noisers.PositionsNoiser`.
    """

    def __init__(
        self,
        sde_class: SDE = VE,
        sde_kwargs: Optional[Dict] = None,
        sde: Optional[SDE] = None,
        distribution: Distribution = Normal(),
        prior: Distribution = UniformCell(),
        **kwargs,
    ) -> None:
        super().__init__(
            sde_class=sde_class,
            sde_kwargs=sde_kwargs,
            distribution=distribution,
            prior=prior,
            sde=sde,
            **kwargs,
        )

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this noiser.

        Distribution and prior are class-fixed defaults and excluded so that
        Hydra round-trip instantiation does not conflict with the explicit
        constructor defaults.
        """
        hparams = super().get_hparams()
        hparams.pop("distribution", None)
        hparams.pop("prior", None)
        return hparams


class ConfinedCellPositions(Positions):
    """Positions noiser with :class:`~agedi.diffusion.distributions.UniformCellConfined`
    prior and :class:`~agedi.diffusion.distributions.TruncatedNormal` noise distribution.

    Suited for surface adsorption or porous-material systems where atoms are
    confined to a Z-range within the unit cell.  Inherits from
    :class:`Positions`; the SDE can still be chosen freely.

    Parameters
    ----------
    sde_class : SDE, optional
        Class of the SDE to use.  Defaults to :class:`~agedi.diffusion.sdes.VE`.
        Ignored when *sde* is provided.
    sde_kwargs : dict, optional
        Keyword arguments forwarded to *sde_class*.
        Ignored when *sde* is provided.
    sde : SDE, optional
        Pre-instantiated SDE object.
    **kwargs
        Additional keyword arguments forwarded to
        :class:`~agedi.diffusion.noisers.PositionsNoiser`.
    """

    def __init__(
        self,
        sde_class: SDE = VE,
        sde_kwargs: Optional[Dict] = None,
        sde: Optional[SDE] = None,
        distribution: Distribution = TruncatedNormal(),
        prior: Distribution = UniformCellConfined(),
        **kwargs,
    ) -> None:
        super().__init__(
            sde_class=sde_class,
            sde_kwargs=sde_kwargs,
            distribution=distribution,
            prior=prior,
            sde=sde,
            **kwargs,
        )

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this noiser.

        Distribution and prior are class-fixed defaults and excluded so that
        Hydra round-trip instantiation does not conflict with the explicit
        constructor defaults.
        """
        hparams = super().get_hparams()
        hparams.pop("distribution", None)
        hparams.pop("prior", None)
        return hparams
