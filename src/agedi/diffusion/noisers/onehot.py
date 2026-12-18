"""Gaussian diffusion of elements as one-hot vectors."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from agedi.data import AtomsGraph
from agedi.diffusion.sdes import SDE, VP

from .types import Types

#: Batch attribute with the noised one-hot vectors, shape ``(n_atoms, n_classes)``.
ONE_HOT = "x_onehot"


class OneHotTypes(Types):
    r"""Diffuse one-hot vectors of the elements with Gaussian noise.

    The treatment of EDM (Hoogeboom et al. 2022): the vector :math:`s\, e_{x_0}` of an
    atom becomes :math:`z_t = \mu_t s\, e_{x_0} + \sigma_t \epsilon`, the network
    predicts :math:`\epsilon`, and the loss is its mean squared error.  Generated
    vectors are rounded to the element with the largest component.

    The network has to see :math:`z_t`, which
    :class:`~agedi.models.conditionings.OneHotTypesConditioning` passes to it.  The
    elements of the graph are :math:`z_t` rounded at all times, so trajectories, force
    fields and the element embeddings of the backbone work as for
    :class:`~agedi.diffusion.noisers.Types`.

    Inpainting is not supported.

    Parameters
    ----------
    sde : SDE, optional
        Variance-preserving process of the vectors.  Defaults to
        :class:`~agedi.diffusion.sdes.VP`.
    scale : float, optional
        Length :math:`s` of the clean vectors, relative to the unit variance of the
        prior.
    **kwargs
        ``n_classes``, ``type_map`` and the arguments of
        :class:`~agedi.diffusion.noisers.Noiser`.
    """

    def __init__(self, sde: Optional[SDE] = None, scale: float = 1.0, **kwargs) -> None:
        """Initialise the noiser."""
        super().__init__(**kwargs)
        # Not called ``sde``: samplers integrate the graph attribute ``key`` of noisers
        # with that attribute themselves, but the state here is another one.
        self.process = sde if sde is not None else VP()
        self.scale = scale

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this noiser."""
        hparams = super().get_hparams()
        for name in (
            "noise_schedule", "corruption", "loss", "d3pm_steps", "d3pm_auxiliary"
        ):
            del hparams[name]
        return {**hparams, "sde": self.process.get_hparams(), "scale": self.scale}

    def _frozen(self, batch: AtomsGraph) -> torch.Tensor:
        """Atoms whose element is neither noised nor trained on."""
        return batch.get_mask(self.key)

    def _clean_vectors(self, types: torch.Tensor) -> torch.Tensor:
        """Scaled one-hot vectors of compact type indices."""
        one_hot = F.one_hot(types, num_classes=self.n_classes)
        return self.scale * one_hot.to(torch.get_default_dtype())

    def _moments(self, time: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mean factor and standard deviation at *time*."""
        return self.process.mean(time), self.process.var(time).clamp(min=1e-12).sqrt()

    def _set_vectors(self, batch: AtomsGraph, vectors: torch.Tensor) -> None:
        """Store vectors and the elements they round to, keeping frozen atoms."""
        types = batch[self.key]
        frozen = self._frozen(batch)
        rounded = vectors.masked_fill(~self._allowed(batch), -torch.inf).argmax(dim=-1)
        vectors = torch.where(frozen[:, None], self._clean_vectors(types), vectors)
        batch.add_batch_attr(ONE_HOT, vectors, type="node")
        batch[self.key] = torch.where(frozen, types, rounded)

    def _random_vectors(self, batch: AtomsGraph) -> torch.Tensor:
        """Unit Gaussian noise in the components of the allowed elements."""
        allowed = self._allowed(batch)
        return torch.randn(allowed.shape, device=allowed.device) * allowed

    def finalize_start(self, graph: AtomsGraph) -> None:
        """Draw the start vectors from the prior."""
        self._set_vectors(graph, self._random_vectors(graph))

    def _noise(self, batch: AtomsGraph) -> AtomsGraph:
        """Add noise to the one-hot vectors and round them."""
        if self._type_map is not None:
            batch[self.key] = self._lookup(self._atomic_to_compact, batch[self.key])
        mean, std = self._moments(batch.time)
        noise = self._random_vectors(batch)
        vectors = mean * self._clean_vectors(batch[self.key]) + std * noise
        self._set_vectors(batch, vectors)
        batch.add_batch_attr(self.key + "_noise", noise, type="node")
        return batch

    def _loss(self, batch: AtomsGraph) -> torch.Tensor:
        """Mean squared error of the predicted noise over the allowed elements."""
        allowed = self._allowed(batch)
        error = batch[self.key + "_score"] - batch[self.key + "_noise"]
        losses = (error.square() * allowed).sum(dim=-1) / allowed.sum(dim=-1)
        return batch.apply_mask(losses, key=self.key).mean()

    def _clean_estimate(self, batch: AtomsGraph) -> torch.Tensor:
        """Clean vectors that follow from the predicted noise."""
        mean, std = self._moments(batch.time)
        noise = batch[self.key + "_score"] * self._allowed(batch)
        return (batch[ONE_HOT] - std * noise) / mean

    def _finish(self, batch: AtomsGraph) -> AtomsGraph:
        """Round the estimate of the clean vectors and convert to atomic numbers."""
        self._set_vectors(batch, self._clean_estimate(batch))
        batch[self.key] = self.decode_state(batch[self.key])
        return batch

    def _denoise(self, batch: AtomsGraph, delta_t: float, last: bool) -> AtomsGraph:
        """Euler-Maruyama step of the reverse SDE; the last step rounds."""
        if last:
            return self._finish(batch)
        time, vectors = batch.time, batch[ONE_HOT]
        _, std = self._moments(time)
        score = -batch[self.key + "_score"] * self._allowed(batch) / std
        g = self.process.diffusion(time)
        vectors = vectors + delta_t * (g**2 * score - self.process.drift(vectors, time))
        vectors = vectors + g * delta_t**0.5 * self._random_vectors(batch)
        self._set_vectors(batch, vectors)
        return batch

    def ancestral_step(
        self, batch: AtomsGraph, delta_t: torch.Tensor, last: bool
    ) -> AtomsGraph:
        """Sample the Gaussian posterior given the predicted clean vectors (DDPM)."""
        if last:
            return self._finish(batch)
        mean, std = self._moments(batch.time)
        earlier_mean, earlier_std = self._moments(
            self._earlier_time(batch.time, delta_t)
        )
        ratio = mean / earlier_mean
        variance = (std**2 - ratio**2 * earlier_std**2).clamp(min=0.0)
        vectors = (
            ratio * earlier_std**2 * batch[ONE_HOT]
            + earlier_mean * variance * self._clean_estimate(batch)
        ) / std**2
        noise_std = variance.sqrt() * earlier_std / std
        self._set_vectors(batch, vectors + noise_std * self._random_vectors(batch))
        return batch

    def forward_marginal(self, batch: AtomsGraph, ref: torch.Tensor) -> torch.Tensor:
        """Not supported: inpainting stores its states in the graph attribute."""
        raise NotImplementedError("OneHotTypes does not support inpainting.")
