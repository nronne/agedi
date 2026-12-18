from typing import Callable, Dict, List, Optional, Sequence
import torch
import torch.nn.functional as F
import numpy as np

from agedi.data import AtomsGraph
from agedi.diffusion.noisers import Noiser
from agedi.diffusion.distributions import Constant, Categorical
from agedi.utils.log_linear import log_linear_total_noise


class NoiseSchedule:
    """Noise schedule for the discrete type diffusion model (Q matrix).

    Implements an exponential noise schedule parameterised by *beta_min* and
    *beta_max*, following the score-entropy discrete diffusion formulation.
    """

    def __init__(self, beta_min: float, beta_max: float) -> None:
        """The noise schedule for the type noiser Q

        Parameters
        ----------
        beta_min : float
            The minimum beta value
        beta_max : float
            The maximum beta value

        """
        self.beta_min = beta_min
        self.beta_max = beta_max

    def get_hparams(self) -> Dict:
        """Return hyperparameters sufficient to reconstruct this noise schedule.

        Returns
        -------
        dict
            Hyperparameter dictionary with ``_target_``, ``beta_min``, and
            ``beta_max``.
        """
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            "beta_min": self.beta_min,
            "beta_max": self.beta_max,
        }

    def _beta_t(self, time: torch.Tensor) -> torch.Tensor:
        """Beta function for the type noiser Q

        Parameters
        ----------
        time : torch.Tensor
            Diffusion time

        Returns
        -------
        torch.Tensor
            The beta value for the given time
        
        """
        return self.beta_min + (self.beta_max - self.beta_min) * time

    def rate_noise(self, time: torch.Tensor) -> torch.Tensor:
        """The rate of change of the noise i.e. g(t)

        Parameters
        ----------
        time : torch.Tensor
            The diffusion time

        Returns
        -------
        torch.Tensor
           The rate of change of the noise
        """
        return (
            self.beta_min ** (1 - time)
            * self.beta_max**time
            * (np.log(self.beta_max) - np.log(self.beta_min))
        )

    def total_noise(self, time: torch.Tensor) -> torch.Tensor:
        """Total noise at time t

        Given as the integral of the rate of change of the noise i.e.
        \int_0^t g(t) dt + g(0)

        Parameters
        ----------
        time : torch.Tensor
            The diffusion time

        Returns
        -------
        torch.Tensor
            The total noise at time t
        
        """
        return self.beta_min ** (1 - time) * self.beta_max**time


class LogLinearNoiseSchedule(NoiseSchedule):
    r"""Schedule under which a fraction ``(1 - eps) * t`` of the elements is masked.

    The total noise is :math:`\sigma(t) = -\log(1 - (1 - \epsilon) t)`.  This is the
    schedule of MatterGen, up to *eps*, which keeps the noise finite at t=1.

    Parameters
    ----------
    eps : float
        Fraction of the elements that is still unmasked at t=1.
    """

    def __init__(self, eps: float = 1e-3) -> None:
        """Initialise the schedule."""
        self.eps = eps

    def get_hparams(self) -> Dict:
        """Return hyperparameters sufficient to reconstruct this noise schedule."""
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            "eps": self.eps,
        }

    def rate_noise(self, time: torch.Tensor) -> torch.Tensor:
        """Return the time derivative of the total noise."""
        return (1 - self.eps) / (1 - (1 - self.eps) * time)

    def total_noise(self, time: torch.Tensor) -> torch.Tensor:
        """Return the total noise at *time*."""
        return log_linear_total_noise(time, self.eps)


class Transition:
    """Placeholder class for transition matrix representations."""


class Types(Noiser):
    """Type noiser.

    Based on score entropy and discrete diffusion model.
    See https://arxiv.org/abs/2310.16834 for more details.

    By default the elements are corrupted into an absorbing state (index 0) and the
    network is trained with the score entropy.  Both can be swapped, for ablations:

    * ``corruption="uniform"`` replaces elements by random ones instead.  With the
      same noise schedule, an element is redrawn exactly when it would be absorbed.
    * ``loss="d3pm"`` trains the variational bound of D3PM
      (https://arxiv.org/abs/2107.03006).  The network output then means the logits
      of the clean element instead of the logarithms of ratios of marginals.

    Sampling works in the same way for all combinations, since the predicted clean
    elements determine the ratios.  For Gaussian diffusion of one-hot vectors see
    :class:`~agedi.diffusion.noisers.OneHotTypes`.

    """

    _key = "x"
    encodes_state = True

    def __init__(
        self,
        prior=Constant(0),
        distribution=Categorical(),
        noise_schedule: NoiseSchedule = NoiseSchedule(0.01, 3.0),
        sampling_mask: Optional[torch.Tensor] = None,
        n_classes: int = 100,
        type_map: Optional[List[int]] = None,
        corruption: str = "absorbing",
        loss: str = "score_entropy",
        d3pm_steps: int = 100,
        d3pm_auxiliary: float = 0.0,
        vocabularies: Optional[Sequence[Sequence[int]]] = None,
        **kwargs
    ) -> None:
        """Initialize the types noiser.

        Parameters
        ----------
        prior : Distribution, optional
            Prior distribution for atomic types (defaults to absorbing state 0).
        distribution : Distribution, optional
            Categorical distribution used for sampling during denoising.
        noise_schedule : NoiseSchedule, optional
            Noise schedule controlling the forward corruption rate.
        sampling_mask : torch.Tensor, optional
            Boolean mask restricting which element types can be sampled.
        n_classes : int, optional
            Number of element-type classes (i.e. size of the type vocabulary).
            Defaults to ``100``, which covers all elements up to Fermium.
            Overridden by ``len(type_map)`` when *type_map* is provided.
        type_map : List[int], optional
            Mapping from compact indices to atomic numbers.  ``type_map[0]``
            must be ``0`` (the absorbing state) and ``type_map[i]`` for
            ``i >= 1`` is the atomic number of the *i*-th element type.
            When provided, ``n_classes`` is set to ``len(type_map)`` and the
            noiser automatically converts between atomic numbers and compact
            indices during noising / denoising.  Useful when training on data
            with a small number of element types to reduce the vocabulary size.
        corruption : str, optional
            ``"absorbing"`` or ``"uniform"``.
        loss : str, optional
            ``"score_entropy"`` or ``"d3pm"``.
        d3pm_steps : int, optional
            Number of steps into which the D3PM loss divides the time from 0 to 1.
            Sampling may use any number of steps.  The first step has a weight of
            ``d3pm_steps`` but is drawn that rarely, so large values make the gradients
            noisy: with the 1000 steps of D3PM, some short trainings failed.
        d3pm_auxiliary : float, optional
            Weight of the cross entropy of the clean element that D3PM optionally
            adds to the bound.  It is relative to the whole bound, not to one of its
            steps: a weight ``w`` in the paper is ``w * d3pm_steps`` here.
        vocabularies : Sequence[Sequence[int]], optional
            Two lists of atomic numbers from *type_map*: the elements of atoms with a
            fixed position, such as a slab, and those of all others, such as an
            adsorbate.  An atom only ever becomes an element of its own list.  By
            default all atoms can have all elements.  Not supported by inpainting.
        **kwargs
            Additional keyword arguments forwarded to :class:`~agedi.diffusion.noisers.Noiser`.
        """
        if type_map is not None:
            n_classes = len(type_map)
        self._check_options(corruption, loss)
        if corruption == "uniform" and sampling_mask is not None:
            raise ValueError("sampling_mask requires corruption='absorbing'.")
        if d3pm_steps < 1:
            raise ValueError(f"d3pm_steps must be positive, got {d3pm_steps}")

        super().__init__(distribution=distribution, prior=prior, **kwargs)

        self.noise_schedule = noise_schedule
        self.sampling_mask = sampling_mask
        self.n_classes = n_classes
        self.corruption = corruption
        self.loss_type = loss
        self.d3pm_steps = d3pm_steps
        self.d3pm_auxiliary = d3pm_auxiliary

        self.vocabularies = None
        if vocabularies is not None:
            if type_map is None:
                raise ValueError("vocabularies requires a type_map.")
            self.vocabularies = [sorted(int(z) for z in v) for v in vocabularies]
            if len(self.vocabularies) != 2 or not all(self.vocabularies):
                raise ValueError("vocabularies must be two lists, neither empty.")
            if unknown := set().union(*self.vocabularies) - set(type_map[1:]):
                raise ValueError(f"{sorted(unknown)} is not in the type_map {type_map}")
            # Row 0 for free atoms and row 1 for those with a fixed position.
            self.register_buffer(
                "_vocabulary_table",
                torch.tensor(
                    [
                        [i > 0 and z in v for i, z in enumerate(type_map)]
                        for v in self.vocabularies[::-1]
                    ]
                ),
            )

        # Build lookup tables for atomic-number ↔ compact-index conversion.
        if type_map is not None:
            self._type_map: Optional[List[int]] = list(type_map)
            self.register_buffer(
                "_type_map_tensor",
                torch.tensor(type_map, dtype=torch.long),
            )
            # _atomic_to_compact[z] = compact index for atomic number z.
            max_z = max(type_map)
            atomic_to_compact = torch.zeros(max_z + 1, dtype=torch.long)
            for compact_idx, z in enumerate(type_map):
                atomic_to_compact[z] = compact_idx
            self.register_buffer("_atomic_to_compact", atomic_to_compact)
        else:
            self._type_map = None
            self._type_map_tensor = None
            self._atomic_to_compact = None

    @staticmethod
    def _check_options(corruption: str, loss: str) -> None:
        """Raise ``ValueError`` for an unknown corruption process or loss."""
        if corruption not in ("absorbing", "uniform"):
            raise ValueError(
                f"corruption must be 'absorbing' or 'uniform', got {corruption!r}"
            )
        if loss not in ("score_entropy", "d3pm"):
            raise ValueError(f"loss must be 'score_entropy' or 'd3pm', got {loss!r}")

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this types noiser."""
        hparams = {
            **super().get_hparams(),
            "noise_schedule": self.noise_schedule.get_hparams(),
            "n_classes": self.n_classes,
            "corruption": self.corruption,
            "loss": self.loss_type,
            "d3pm_steps": self.d3pm_steps,
            "d3pm_auxiliary": self.d3pm_auxiliary,
        }
        if self._type_map is not None:
            hparams["type_map"] = self._type_map
        if self.vocabularies is not None:
            hparams["vocabularies"] = self.vocabularies
        return hparams

    def encode_state(self, numbers: torch.Tensor) -> torch.Tensor:
        """Convert atomic numbers to the indices this noiser diffuses over.

        Parameters
        ----------
        numbers : torch.Tensor
            Atomic numbers.

        Returns
        -------
        torch.Tensor
            Compact indices when a ``type_map`` is configured, otherwise
            *numbers* unchanged.

        Raises
        ------
        ValueError
            If an element is not part of the ``type_map``.
        """
        if self._type_map is None:
            return numbers
        unknown = sorted(set(numbers.unique().tolist()) - set(self._type_map))
        if unknown:
            raise ValueError(
                f"Atomic numbers {unknown} are not in the type_map "
                f"{self._type_map} this model was trained with."
            )
        return self._lookup(self._atomic_to_compact, numbers)

    def decode_state(self, types: torch.Tensor) -> torch.Tensor:
        """Convert the indices this noiser diffuses over to atomic numbers.

        The inverse of :meth:`encode_state`; masked atoms become 0.
        """
        if self._type_map is None:
            return types
        return self._lookup(self._type_map_tensor, types)

    @staticmethod
    def _lookup(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """Index *table* on the device of *index*.

        The model keeps its noisers in a plain list, so moving it to a GPU leaves
        their tensors behind.
        """
        return table.to(index.device)[index]

    def _allowed(self, batch: AtomsGraph) -> torch.Tensor:
        """Elements every atom can have, ``(n_atoms, n_classes)``; never the index 0."""
        if self.vocabularies is not None:
            return self._lookup(self._vocabulary_table, batch.get_mask("pos").long())
        allowed = torch.ones(
            batch[self.key].shape[0],
            self.n_classes,
            dtype=torch.bool,
            device=batch[self.key].device,
        )
        allowed[:, 0] = False
        return allowed

    def _frozen(self, batch: AtomsGraph) -> Optional[torch.Tensor]:
        """Atoms whose element is neither noised nor trained on, or ``None``.

        With the default options that takes an explicit element mask: under the shared
        ``mask``, frozen atoms sit at t=0 and keep the schedule's small residual
        absorption probability, as in earlier releases.
        """
        default = self.corruption == "absorbing" and self.loss_type == "score_entropy"
        if batch.has_modality_mask(self.key) or not default:
            return batch.get_mask(self.key)
        return None

    @staticmethod
    def _draw(allowed: torch.Tensor) -> torch.Tensor:
        """Draw one of the allowed elements for every atom, all equally likely."""
        return torch.rand(allowed.shape, device=allowed.device).masked_fill(
            ~allowed, -1.0
        ).argmax(dim=-1)

    def finalize_start(self, graph: AtomsGraph) -> None:
        """Draw the start elements of uniform corruption.

        The prior leaves the generated atoms at index 0, which is no valid state here.
        """
        if self.corruption == "uniform":
            x = graph[self.key]
            graph[self.key] = torch.where(x == 0, self._draw(self._allowed(graph)), x)

    def _noise(self, batch: AtomsGraph) -> AtomsGraph:
        """Noises the attribute of the atomistic structure.

        Performs the noising of the atomic types.

        Parameters
        ----------
        batch: AtomsGraph
            The atomistic structure (or batch hereof) to be noised.

        Returns
        -------
        AtomsGraph
            The noised atomistic structure (or bach hereof).

        """
        if self._type_map is not None:
            # Remap atomic numbers → compact indices before noising.
            batch[self.key] = self._lookup(self._atomic_to_compact, batch[self.key])

        time = batch.time
        sigma = self.noise_schedule.total_noise(time)
        types = batch[self.key]
        noised_types = self.sample_transition(
            types, sigma.reshape(-1), self._resampled(batch)
        )
        frozen = self._frozen(batch)
        if frozen is not None:
            noised_types = torch.where(frozen, types, noised_types)

        batch[self.key + "_noise"] = noised_types - types
        batch[self.key] = noised_types

        return batch

    def template_values(
        self,
        template: AtomsGraph,
        value: torch.Tensor,
        frozen: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Return the start elements of the atoms of a template, as diffused.

        See :meth:`~agedi.diffusion.noisers.Noiser.template_values`.
        """
        # Atoms that are generated may have elements unknown to the model.
        known = value if frozen is None else torch.where(frozen, value, 0)
        return super().template_values(template, self.encode_state(known), frozen)

    def _denoise(self, batch: AtomsGraph, delta_t: float, last: bool) -> AtomsGraph:
        """Denoises the attribute of the atomistic structure.

        Denoisis the atomic types.

        Parameters
        ----------
        batch: AtomsGraph
            The atomistic structure (or batch hereof) to be denoised.
        delta_t: float
            The time step to be used for the denoising.
        last: bool
            If the last denoising step is performed.

        Returns
        -------
        AtomsGraph
            The denoised atomistic structure (or bach hereof).



        """
        types = batch[self.key]
        score = self._ratios(batch)
        if self.sampling_mask is not None:
            norm = score[:,1:].sum(dim=-1, keepdim=True)
            sampling_mask = self.sampling_mask.to(score.device)
            score = score * sampling_mask
            # get the same norm as the original score
            score[:, 1:] *= (sampling_mask[1:] / norm)



        time = batch.time

        sigma = self.noise_schedule.total_noise(time)
        dsigma = self.noise_schedule.rate_noise(time)
        dist = self.distribution.get_callable(batch)

        if self.corruption == "uniform":
            allowed = self._allowed(batch)
            if last:
                new_types = dist(self._uniform_posterior(types, score, sigma, allowed))
            else:
                n_allowed = allowed.sum(dim=-1, keepdim=True)
                rate = score * allowed / n_allowed
                rate = rate.scatter(-1, types[..., None], 0.0)
                rate = rate.scatter(-1, types[..., None], -rate.sum(-1, keepdim=True))
                new_types = self.sample_rate(dist, types, delta_t * dsigma * rate)
        elif last:
            stag_score = self.staggered_score(score, sigma)
            probs = stag_score * self.transp_transition(types, sigma)
            probs[:, 0] = 0.0  # no adsorb states
            new_types = dist(probs)
        else:
            rev_rate = delta_t * dsigma * self.reverse_rate(types, score)
            new_types = self.sample_rate(dist, types, rev_rate)

        return self._set_types(batch, new_types, last)

    def ancestral_step(
        self, batch: AtomsGraph, delta_t: torch.Tensor, last: bool
    ) -> AtomsGraph:
        r"""Sample the types at the earlier time given the predicted clean types.

        The score of a masked atom is proportional to the probabilities of its clean
        type.  Given the clean type, an atom that is masked at total noise
        :math:`\sigma` is not yet masked at :math:`\sigma' < \sigma` with probability
        :math:`(e^{\sigma - \sigma'} - 1) / (e^\sigma - 1)`.  This is the posterior that
        D3PM (Austin et al. 2021) samples for its absorbing state.  Atoms that have
        a type keep it, and the last step leaves no atom masked.

        With uniform corruption the earlier type is drawn from the posterior that
        follows from the predicted ratios in the same way; here all atoms can change.
        """
        types = batch[self.key]
        if self.corruption == "uniform":
            sigma = self.noise_schedule.total_noise(batch.time)
            if not last:
                sigma = sigma - self.noise_schedule.total_noise(
                    self._earlier_time(batch.time, delta_t)
                )
            probs = self._uniform_posterior(
                types, self._ratios(batch), sigma, self._allowed(batch)
            )
            sampled = self.distribution.get_callable(batch)(probs)
            return self._set_types(batch, sampled, last)

        # The logits of D3PM and the log-ratios of the score entropy differ by a
        # constant, so this holds for both.
        probs = self._clean_probs(batch)[:, 1:]
        if self.sampling_mask is not None:
            probs = probs * self.sampling_mask[1:].to(probs.device)
            probs = probs / probs.sum(dim=-1, keepdim=True)

        if last:
            unmask = torch.ones_like(probs[:, :1])
        else:
            sigma = self.noise_schedule.total_noise(batch.time)
            earlier = self.noise_schedule.total_noise(
                self._earlier_time(batch.time, delta_t)
            )
            unmask = torch.expm1(sigma - earlier) / torch.expm1(sigma)
        probs = torch.cat([1 - unmask, unmask * probs], dim=-1)
        sampled = self.distribution.get_callable(batch)(probs)
        return self._set_types(batch, torch.where(types == 0, sampled, types), last)

    def _set_types(
        self, batch: AtomsGraph, new_types: torch.Tensor, last: bool
    ) -> AtomsGraph:
        """Store new types, keeping frozen ones; as atomic numbers if *last*."""
        types = batch[self.key]
        frozen = self._frozen(batch)
        if frozen is not None:
            new_types = torch.where(frozen, types, new_types)

        batch[self.key] = new_types

        if last:
            # Atomic numbers, so that batch.to_atoms() produces valid ASE Atoms objects.
            batch[self.key] = self.decode_state(new_types)

        return batch

    def _loss(self, batch: AtomsGraph) -> torch.Tensor:
        """Computes the training loss.

        The score is with score entropy training as thus given as score=log(s) and then
        for sampling should be used as a concrete score i.e. exp(score)!

        Parameters
        ----------
        batch: AtomsGraph
            The atomistic structure (or batch hereof) to be noised and denoised.

        Returns
        -------
        float
            The loss of the noised and denoised atomistic structure.


        """
        types = batch[self.key] - batch[self.key + "_noise"]
        noised_types = batch[self.key]
        score = batch[self.key + "_score"]  # am I missing a exp here?

        time = batch.time
        sigma = self.noise_schedule.total_noise(time)
        dsigma = self.noise_schedule.rate_noise(time)

        if self.loss_type == "d3pm":
            losses = self.d3pm_loss(batch, types)
            # The bound is already a rate per unit time.
            dsigma = torch.ones_like(dsigma)
        elif self.corruption == "uniform":
            losses = self.uniform_score_entropy(
                score, sigma, noised_types, types, self._allowed(batch)
            )
        else:
            allowed = None if self.vocabularies is None else self._allowed(batch)
            losses = self.score_entropy(score, sigma, noised_types, types, allowed)
        if self._frozen(batch) is not None:
            losses = batch.apply_mask(losses, key=self.key)
        # dsigma is (n_atoms, 1) and losses (n_atoms,): flatten, or the product
        # broadcasts to (n_atoms, n_atoms) and loses the per-atom weighting.
        loss = (dsigma.reshape(-1) * losses).mean()

        return loss

    def _clean_probs(self, batch: AtomsGraph) -> torch.Tensor:
        """Softmax of the network output over the elements; zero for index 0."""
        logits = batch[self.key + "_score"].masked_fill(
            ~self._allowed(batch), -torch.inf
        )
        return F.pad(torch.softmax(logits[:, 1:], dim=-1), (1, 0))

    def _ratios(self, batch: AtomsGraph) -> torch.Tensor:
        r"""Ratios of marginals :math:`p_t(y) / p_t(x)` for the current types *x*.

        The exponential of the network output if that was trained with the score
        entropy.  Otherwise the expectation of :math:`q(y | x_0) / q(x | x_0)` over
        the predicted clean types :math:`x_0`.
        """
        output = batch[self.key + "_score"]
        types = batch[self.key]
        if self.loss_type == "score_entropy":
            ratios = output.exp()
            if self.corruption == "uniform":
                ratios = ratios * self._allowed(batch)
                ratios = ratios.scatter(-1, types[..., None], 1.0)
            elif self.vocabularies is not None:
                ratios = ratios * self._allowed(batch)
            return ratios

        probs = self._clean_probs(batch)
        sigma = self.noise_schedule.total_noise(batch.time)
        if self.corruption == "absorbing":
            # Only used for masked atoms; the others have no transition left to undo.
            return probs / torch.expm1(sigma)
        allowed = self._allowed(batch)
        weights = probs / self._uniform_marginal(types, sigma, allowed)
        return self._uniform_transition(weights, sigma, allowed)

    @staticmethod
    def _uniform_transition(
        values: torch.Tensor, sigma: torch.Tensor, allowed: torch.Tensor
    ) -> torch.Tensor:
        r"""Apply :math:`e^{-\sigma} I + (1 - e^{-\sigma}) J / M` to *values*.

        This is the transition matrix of uniform corruption between the :math:`M`
        allowed types, which is symmetric.  *sigma* has shape ``(n_atoms, 1)``; a
        negative value gives the inverse matrix.
        """
        total = values.sum(dim=-1, keepdim=True) / allowed.sum(dim=-1, keepdim=True)
        mixed = torch.exp(-sigma) * values - torch.expm1(-sigma) * total
        return mixed * allowed

    def _uniform_marginal(
        self, x: torch.Tensor, sigma: torch.Tensor, allowed: torch.Tensor
    ) -> torch.Tensor:
        """Transition probabilities between *x* and every type, in either direction."""
        one_hot = F.one_hot(x, num_classes=self.n_classes).to(sigma.dtype)
        marginal = self._uniform_transition(one_hot, sigma, allowed)
        # Types that are not allowed have no weight wherever this is a divisor.
        return torch.where(allowed, marginal, torch.ones_like(marginal))

    def _uniform_posterior(
        self,
        x: torch.Tensor,
        ratios: torch.Tensor,
        dsigma: torch.Tensor,
        allowed: torch.Tensor,
    ) -> torch.Tensor:
        """Probabilities of the types before the last *dsigma* of the total noise.

        By Bayes' rule, the marginals at the earlier time, which the inverse
        transition gives, times the probability of going from there to *x*.
        """
        earlier = self._uniform_transition(ratios, -dsigma, allowed).clamp(min=0.0)
        return earlier * self._uniform_marginal(x, dsigma, allowed) * allowed

    def _resampled(self, batch: AtomsGraph) -> Optional[torch.Tensor]:
        """Values that corrupted atoms take; ``None`` for the absorbing state."""
        if self.corruption == "absorbing":
            return None
        return self._draw(self._allowed(batch))

    def sample_transition(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample the transition vector for the types

        This corresponds to noising the types in the discrete diffusion model

        Parameters
        ----------
        x: torch.Tensor
            The current types
        sigma: torch.Tensor
            The total noise
        target: torch.Tensor, optional
            The values of the types that are corrupted.  The absorbing state by
            default.

        Returns
        -------
        torch.Tensor
            The noised types

        """
        move_chance = 1 - (-sigma).exp()
        move_indices = torch.rand(*x.shape, device=x.device) < move_chance
        x_pert = torch.where(move_indices, 0 if target is None else target, x)
        return x_pert

    def score_entropy(
        self,
        score: torch.Tensor,
        sigma: torch.Tensor,
        x: torch.Tensor,
        x0: torch.Tensor,
        allowed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes the score entropy loss

        Parameters
        ----------
        score: torch.Tensor
            The score
        sigma: torch.Tensor
            The total noise
        x: torch.Tensor
            The noised types
        x0: torch.Tensor
            The original types
        allowed: torch.Tensor, optional
            The types each atom can have.  All by default.

        Returns
        -------
        torch.Tensor
            The score entropy loss
        
        """
        rel_ind = x == 0
        esigm1 = torch.where(sigma < 0.5, torch.expm1(sigma), torch.exp(sigma) - 1)

        # ratio = 1 / esigm1.expand_as(x)[rel_ind]
        ratio = 1 / esigm1[rel_ind]
        other_ind = x0[rel_ind]

        # negative_term
        neg_term = ratio * torch.gather(score[rel_ind], -1, other_ind[..., None])

        # positive term
        ratios = score[rel_ind][:, 1:].exp()
        if allowed is not None:
            ratios = torch.where(allowed[rel_ind][:, 1:], ratios, 0.0)
        pos_term = ratios.sum(dim=-1)

        # constant term
        const = ratio * (ratio.log() - 1)

        entropy = torch.zeros(*x.shape, device=x.device)

        entropy[rel_ind] += pos_term - neg_term.reshape(-1) + const.reshape(-1)
        return entropy

    def uniform_score_entropy(
        self,
        score: torch.Tensor,
        sigma: torch.Tensor,
        x: torch.Tensor,
        x0: torch.Tensor,
        allowed: torch.Tensor,
    ) -> torch.Tensor:
        r"""Score entropy for uniform corruption, per unit of the total noise.

        With the true ratios :math:`r_y = q(y | x_0) / q(x | x_0)` and the predicted
        :math:`s_y`, the sum of :math:`s_y - r_y \log s_y + r_y (\log r_y - 1)` over all
        other types *y*, times the rate :math:`1 / M` of each transition.  It is zero
        for the true ratios.

        Parameters
        ----------
        score: torch.Tensor
            The logarithms of the predicted ratios.
        sigma: torch.Tensor
            The total noise, shape ``(n_atoms, 1)``.
        x, x0: torch.Tensor
            The noised and the original types.
        allowed: torch.Tensor
            The types each atom can have.

        Returns
        -------
        torch.Tensor
            The loss of every atom.
        """
        marginal = self._uniform_marginal(x0, sigma, allowed)
        ratio = marginal / marginal.gather(-1, x[..., None])
        terms = score.exp() - ratio * score + ratio * (ratio.log() - 1)
        others = allowed.scatter(-1, x[..., None], False)
        terms = torch.where(others, terms, torch.zeros_like(terms))
        return terms.sum(dim=-1) / allowed.sum(dim=-1)

    def d3pm_loss(self, batch: AtomsGraph, x0: torch.Tensor) -> torch.Tensor:
        r"""Variational bound of D3PM, estimated from a single step.

        The time from 0 to 1 is divided into ``d3pm_steps`` steps of length
        :math:`\Delta`.  For :math:`t > \Delta` the loss is
        :math:`\mathrm{KL}(q(x_{t-\Delta} | x_t, x_0) \| p(x_{t-\Delta} | x_t))`, and
        otherwise the negative log-likelihood of the clean type.  It is divided by
        :math:`\Delta`, so that its mean over *t* is the sum over all steps and it has
        the scale of the score entropy.

        Parameters
        ----------
        batch: AtomsGraph
            The noised structures with the network output.
        x0: torch.Tensor
            The original types.

        Returns
        -------
        torch.Tensor
            The loss of every atom.
        """
        x = batch[self.key]
        allowed = self._allowed(batch)
        logits = batch[self.key + "_score"].masked_fill(~allowed, -torch.inf)
        cross_entropy = F.cross_entropy(logits, x0, reduction="none")

        step = 1.0 / self.d3pm_steps
        first = (batch.time <= step).reshape(-1)
        sigma = self.noise_schedule.total_noise(batch.time)
        earlier = self.noise_schedule.total_noise(
            self._earlier_time(batch.time, step)
        )

        if self.corruption == "absorbing":
            # The posteriors differ only in the type that a masked atom gets if it is
            # unmasked in this step.
            unmask = (torch.expm1(sigma - earlier) / torch.expm1(sigma)).reshape(-1)
            divergence = torch.where(first, 1.0, unmask) * cross_entropy
            divergence = torch.where(x == 0, divergence, 0.0)
        else:
            marginal = self._uniform_marginal(x, sigma, allowed)
            transition = self._uniform_marginal(x, sigma - earlier, allowed)

            def posterior(probs: torch.Tensor) -> torch.Tensor:
                """Distribution at the earlier time, given that of the clean type."""
                values = self._uniform_transition(probs / marginal, earlier, allowed)
                # Positive, as the logarithm is taken; allowed types always are.
                return torch.where(allowed, transition * values, 1.0)

            true = posterior(F.one_hot(x0, num_classes=self.n_classes).to(sigma.dtype))
            predicted = posterior(torch.softmax(logits, dim=-1))
            divergence = (true * (true.log() - predicted.log())).sum(dim=-1)
            divergence = torch.where(first, cross_entropy, divergence)

        return divergence / step + self.d3pm_auxiliary * cross_entropy

    def transp_rate(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the i'th row of the rate transition matrix Q

        Can be used to compute the reverse rate

        Parameters
        ----------
        x: torch.Tensor
           The types

        Returns
        -------
        torch.Tensor
            The i'th row of the rate transition matrix Q
        
        """
        edge = -F.one_hot(x, num_classes=self.n_classes)
        edge[x == 0] += 1
        return edge

    def reverse_rate(self, x: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        """Constructs the reverse rate.

        The reverse rate is given as the score * transp_rate

        Parameters
        ----------
        x: torch.Tensor
            The types
        score: torch.Tensor
            The score

        Returns
        -------
        torch.Tensor
            The reverse rate
        
        """
        normalized_rate = self.transp_rate(x) * score

        normalized_rate.scatter_(-1, x[..., None], torch.zeros_like(normalized_rate))
        normalized_rate.scatter_(
            -1, x[..., None], -normalized_rate.sum(dim=-1, keepdim=True)
        )

        return normalized_rate

    def sample_rate(self, callable: "Callable", x: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        """Sample the rate

        Explain more...

        Parameters
        ----------
        callable: Callable
            Callable function defining the categorical distribution
        x: torch.Tensor
            The types
        rate: torch.Tensor
            The rate

        Returns
        -------
        torch.Tensor
           The sampled rate
        """
        return callable(F.one_hot(x, num_classes=self.n_classes).to(rate) + rate)

    def staggered_score(self, score: torch.Tensor, dsigma: torch.Tensor) -> torch.Tensor:
        """Computes the staggered score

        Computes p_{sigma - dsigma}(z) / p_{sigma}(x), which is approximated with
        e^{-{dsigma} E} score

        Parameters
        ----------
        score: torch.Tensor
            The score
        dsigma: torch.Tensor
            The rate noise

        Returns
        -------
        torch.Tensor
            The staggered score
        """
        score = score.clone()  # yeah yeah whatever we should probably do this
        extra_const = (1 - (dsigma).exp()) * score.sum(dim=-1, keepdim=True)
        score *= dsigma.exp()
        score[..., 0] += extra_const.squeeze(-1)
        return score

    def transp_transition(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Compute the transition matrix for the types

        Explain more..

        Parameters
        ----------
        x: torch.Tensor
            The types
        sigma: torch.Tensor
            The total noise

        Returns
        -------
        torch.Tensor
            The transition matrix
        """
        # sigma = unsqueeze_as(sigma, i[..., None])
        edge = (-sigma).exp() * F.one_hot(x, num_classes=self.n_classes)
        edge += torch.where(x == 0, 1 - (-sigma).squeeze(-1).exp(), 0)[..., None]
        return edge


    def forward_marginal(self, batch: AtomsGraph, ref: torch.Tensor) -> torch.Tensor:
        """Sample ``q(x_t | x_0=ref)`` of the discrete diffusion.

        ``ref`` is expected in atomic-number space (matching ``batch.x0`` as
        stored by inpainting graph initialisation).  When a ``type_map`` is
        configured, it is converted to compact-index space first — mirroring
        the conversion :meth:`_noise` performs on its input — so that the
        returned sample lives in the same space as ``batch.x`` during
        intermediate (non-final) reverse-diffusion steps.

        See :meth:`~agedi.diffusion.noisers.Noiser.forward_marginal`.
        """
        if self.vocabularies is not None:
            # The slab is not marked by fixed positions there.
            raise NotImplementedError(
                "Inpainting does not support separate vocabularies."
            )
        if self._type_map is not None:
            ref = self._lookup(self._atomic_to_compact, ref)
        sigma = self.noise_schedule.total_noise(batch.time).reshape(-1)
        return self.sample_transition(ref, sigma, self._resampled(batch))

    def renoise(
        self,
        batch: AtomsGraph,
        current: torch.Tensor,
        t_from: torch.Tensor,
        t_to: torch.Tensor,
    ) -> torch.Tensor:
        """Forward step of the chain from ``t_from`` to ``t_to``.

        The absorbing-state process is memoryless once an atom has *not* yet
        been absorbed: the probability of transitioning to the absorbing
        state (index ``0``) between ``t_from`` and ``t_to`` depends only on
        the noise accumulated in that interval, independent of history. Atoms
        already at the absorbing state remain there.  With uniform corruption an atom
        is redrawn with the same probability.

        See :meth:`~agedi.diffusion.noisers.Noiser.renoise`.
        """
        sigma_from = self.noise_schedule.total_noise(t_from).reshape(-1)
        sigma_to = self.noise_schedule.total_noise(t_to).reshape(-1)
        move_chance = 1 - torch.exp(-(sigma_to - sigma_from))
        move = torch.rand_like(move_chance) < move_chance
        target = self._resampled(batch)
        if target is None:
            target = torch.zeros_like(current)
        return torch.where(move, target, current)


#: Backward-compatible alias for :class:`Types`.
TypesNoiser = Types
