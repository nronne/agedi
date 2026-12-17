from typing import Dict, Optional

import torch

from agedi.data import AtomsGraph
from agedi.diffusion.distributions import Distribution, Normal, StandardNormal
from agedi.diffusion.noisers.base import Noiser
from agedi.diffusion.sdes import SDE, VP
from agedi.diffusion.sdes.noise_schedules import Linear
from agedi.utils.lattice import (
    check_cell_dof,
    check_inplane_cell,
    free_components,
    symmetrize_cell,
)

#: MatterGen's default limit density of 0.05 atoms/Å^3, as a volume per atom.
_DEFAULT_ATOMIC_VOLUME = 20.0


class Cell(Noiser):
    r"""Variance-preserving diffusion of the unit cell.

    Follows MatterGen (Zeni et al., Nature 2025).  Training cells are first
    reduced to their symmetric form, which rotates the structure but keeps its
    fractional coordinates, and only the independent entries of that symmetric
    matrix are diffused.  They drift towards a cube of side

    .. math::
        \mu(n) = (n \, v)^{1/3}

    with *n* the number of atoms and *v* the mean volume per atom, with a
    standard deviation proportional to :math:`\mu(n)`.

    *dof* selects which components are free:

    ``"full"``
        All six, for bulk crystals.
    ``"inplane"``
        The three of a and b, for 2D materials with a and b in the xy plane
        and c along z.  The limit is a square of area *n* times the mean area
        per atom.  c, and with it the vacuum, is padding: every training
        structure keeps its own, and it is never changed in sampling.
    ``"frozen"``
        None, for clusters and slabs.  The cell is left untouched.

    Components that are not free keep their exact values.

    Changing the cell keeps the fractional coordinates, so this noiser is used
    with :class:`~agedi.diffusion.noisers.FractionalPositions` rather than
    with a Cartesian positions noiser.

    The network output ``cell_score`` is a symmetric ``(n_graphs, 3, 3)``
    matrix predicting the added unit noise.

    Parameters
    ----------
    dof : str, optional
        ``"full"`` (default), ``"inplane"`` or ``"frozen"``.
    extent_per_atom : float, optional
        Mean volume per atom in Å^3, or for ``"inplane"`` mean area per atom in
        Å^2, of the training data.  Defaults to 20 Å^3; required for
        ``"inplane"``.
    height : float, optional
        Length of c in Å used in ``"inplane"`` sampling when no cell is given.
    relative_std : float, optional
        Standard deviation of the prior relative to the side length.  The
        default equals MatterGen's :math:`0.5\,n^{1/3}` Å for MP-20.
    sde : VP, optional
        Defaults to MatterGen's linear schedule from 0.1 to 20.
    distribution, prior : Distribution, optional
        Distribution of the noise and of the rescaled prior.
    loss_scaling : float, optional
        Weight of this loss.
    """

    _key = "cell"
    acts_on_cell = True

    def __init__(
        self,
        dof: str = "full",
        extent_per_atom: Optional[float] = None,
        height: Optional[float] = None,
        relative_std: float = 0.1932,
        sde: Optional[SDE] = None,
        distribution: Optional[Distribution] = None,
        prior: Optional[Distribution] = None,
        loss_scaling: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(
            distribution if distribution is not None else Normal(),
            prior if prior is not None else StandardNormal(),
            loss_scaling=loss_scaling,
            **kwargs,
        )
        self.dof = check_cell_dof(dof)
        if extent_per_atom is None:
            if dof == "inplane":
                raise ValueError(
                    "extent_per_atom (mean area per atom, in Å^2) is required "
                    "for dof='inplane'."
                )
            extent_per_atom = _DEFAULT_ATOMIC_VOLUME
        if extent_per_atom <= 0:
            raise ValueError("extent_per_atom must be positive.")
        self.extent_per_atom = float(extent_per_atom)
        self.height = None if height is None else float(height)
        self.relative_std = relative_std

        if sde is None:
            sde = VP(beta_min=0.1, beta_max=20.0, noise_schedule=Linear)
        if not isinstance(sde, VP):
            raise ValueError("Cell needs a variance-preserving SDE.")
        self.sde = sde

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this noiser."""
        return {
            **super().get_hparams(),
            "dof": self.dof,
            "extent_per_atom": self.extent_per_atom,
            "height": self.height,
            "relative_std": self.relative_std,
            "sde": self.sde.get_hparams(),
        }

    @property
    def is_frozen(self) -> bool:
        """Whether this noiser leaves the cell untouched."""
        return self.dof == "frozen"

    @property
    def accepts_cell(self) -> bool:
        """Whether a given cell is used, if only for the length of c."""
        return self.dof != "full"

    # ------------------------------------------------------------------
    # Rescaled coordinates, in which the process is a standard VP diffusion
    # ------------------------------------------------------------------

    def _limit(self, batch: AtomsGraph) -> torch.Tensor:
        """Side length of the prior's mean cell, shape ``(n_graphs, 1)``."""
        n = batch.n_atoms.view(-1, 1).to(batch.cell.dtype)
        dimension = 2 if self.dof == "inplane" else 3
        return (n * self.extent_per_atom) ** (1 / dimension)

    def _mean(self, side: torch.Tensor) -> torch.Tensor:
        rows, cols = free_components(self.dof)
        diagonal = torch.tensor(
            [float(i == j) for i, j in zip(rows, cols)],
            dtype=side.dtype,
            device=side.device,
        )
        return side * diagonal

    def _encode(self, batch: AtomsGraph, cell: torch.Tensor) -> torch.Tensor:
        """Free components of *cell*, shifted and scaled by the prior."""
        rows, cols = free_components(self.dof)
        side = self._limit(batch)
        return (cell[:, rows, cols] - self._mean(side)) / (self.relative_std * side)

    def _decode(
        self, batch: AtomsGraph, values: torch.Tensor, base: torch.Tensor
    ) -> torch.Tensor:
        """Write rescaled free components into a copy of the cells *base*."""
        rows, cols = free_components(self.dof)
        side = self._limit(batch)
        values = values * self.relative_std * side + self._mean(side)
        cell = base.clone()
        cell[:, rows, cols] = values
        cell[:, cols, rows] = values
        return cell

    @staticmethod
    def _graph_time(batch: AtomsGraph, time: torch.Tensor) -> torch.Tensor:
        """Time of each graph, shape ``(n_graphs, 1)``.

        Frozen atoms sit at time zero, so this is the maximum over the atoms.
        """
        n_graphs = batch.n_atoms.numel()
        index = torch.repeat_interleave(
            torch.arange(n_graphs, device=time.device), batch.n_atoms.view(-1)
        )
        out = torch.zeros(n_graphs, dtype=time.dtype, device=time.device)
        return out.scatter_reduce(0, index, time.view(-1), reduce="amax").view(-1, 1)

    @staticmethod
    def _cells(batch: AtomsGraph) -> torch.Tensor:
        return batch.cell.view(-1, 3, 3)

    # ------------------------------------------------------------------
    # Noiser interface
    # ------------------------------------------------------------------

    def initialize_graph(self, batch: AtomsGraph) -> None:
        """Draw the free components from the prior, keeping the others."""
        cell = self._cells(batch)
        if self.is_frozen:
            if batch.pbc.any() and not cell.any():
                raise ValueError("A cell must be given when its dof is 'frozen'.")
            return

        base = torch.zeros_like(cell)
        if self.dof == "inplane":
            check_inplane_cell(cell)
            base[:, 2, 2] = cell[:, 2, 2]
            if not base[:, 2, 2].all():
                if self.height is None:
                    raise ValueError(
                        "The length of c is not generated when dof='inplane': "
                        "give a cell, or set height on the Cell noiser."
                    )
                base[:, 2, 2] = self.height

        values = self.prior._sample(shape=(len(cell), len(free_components(self.dof)[0])))
        batch.cell = self._decode(batch, values.to(cell), base).reshape(-1, 3)

    def _noise(self, batch: AtomsGraph) -> AtomsGraph:
        """Noise the cell; the added unit noise goes to ``cell_noise``."""
        if self.is_frozen:
            return batch
        if self.dof == "inplane":
            check_inplane_cell(self._cells(batch))

        base, _ = symmetrize_cell(self._cells(batch), self.dof)
        clean = self._encode(batch, base)
        t = self._graph_time(batch, batch.time).expand_as(clean)
        noised = self.sde.transition_kernel(clean, t, self.distribution.get_callable(batch))

        batch.cell = self._decode(batch, noised, base).reshape(-1, 3)
        # A structure whose atoms are all frozen is at t=0: no noise, not 0/0.
        noise = torch.where(
            t > 0, self.sde.noise(clean, noised, t), torch.zeros_like(clean)
        )
        batch.add_batch_attr("cell_noise", noise, type="graph")
        return batch

    def _score(self, batch: AtomsGraph, t: torch.Tensor) -> torch.Tensor:
        """Return the score of the rescaled components from the network output."""
        rows, cols = free_components(self.dof)
        epsilon = batch["cell_score"][:, rows, cols]
        epsilon = torch.where(torch.isnan(epsilon), torch.zeros_like(epsilon), epsilon)
        # Correctors also run at t=0, where the variance vanishes.
        sigma = torch.sqrt(self.sde.var(t))
        return -epsilon / torch.where(sigma > 0, sigma, torch.ones_like(sigma))

    def _step(
        self, batch: AtomsGraph, delta_t: torch.Tensor, score_weight: float, noise: bool
    ) -> AtomsGraph:
        """Reverse step with ``score_weight * g^2 * score - f`` as drift."""
        if self.is_frozen:
            return batch
        cell = self._cells(batch)
        values = self._encode(batch, cell)
        t = self._graph_time(batch, batch.time)
        score = self._score(batch, t)
        g = self.sde.diffusion(t)

        values = values + delta_t * (
            score_weight * g**2 * score - self.sde.drift(values, t)
        )
        if noise:
            w = self.distribution.get_callable(batch)
            values = w(values, (torch.sqrt(delta_t) * g).expand_as(values))
        batch.cell = self._decode(batch, values, cell).reshape(-1, 3)
        return batch

    def _denoise(
        self, batch: AtomsGraph, delta_t: torch.Tensor, last: bool
    ) -> AtomsGraph:
        """Euler-Maruyama step of the reverse SDE; no noise on the last step."""
        return self._step(batch, delta_t, 1.0, noise=not last)

    def ancestral_step(
        self, batch: AtomsGraph, delta_t: torch.Tensor, last: bool
    ) -> AtomsGraph:
        """Ancestral step, see :meth:`~agedi.diffusion.noisers.Noiser.ancestral_step`."""
        if self.is_frozen:
            return batch
        cell = self._cells(batch)
        t = self._graph_time(batch, batch.time)
        values, std = self.sde.reverse_transition(
            self._encode(batch, cell),
            self._score(batch, t),
            t,
            self._earlier_time(t, delta_t),
        )
        if not last:
            w = self.distribution.get_callable(batch)
            values = w(values, std.expand_as(values))
        batch.cell = self._decode(batch, values, cell).reshape(-1, 3)
        return batch

    def langevin_correction(
        self,
        batch: AtomsGraph,
        delta_t: torch.Tensor,
        snr: float,
        max_step_size: float = 1e6,
    ) -> AtomsGraph:
        """See :meth:`~agedi.diffusion.noisers.Noiser.langevin_correction`.

        As in MatterGen, the score and the step size refer to the cell in Å, the norms
        run over all entries of the matrix, and the result is replaced by the
        symmetric positive form of the cell it describes.
        """
        if self.is_frozen:
            return batch
        rows, cols = free_components(self.dof)
        cell = self._cells(batch)
        t = self._graph_time(batch, batch.time)
        scale = self.relative_std * self._limit(batch)
        # Cells of structures whose atoms are all frozen stay.
        mobile = t > 0
        score = self._score(batch, t) / scale * mobile
        w = self.distribution.get_callable(batch)
        noise = w(torch.zeros_like(score), torch.ones_like(score)) * mobile

        # Off-diagonal entries appear twice in the matrix.
        weight = score.new_tensor([1.0 if i == j else 2.0 for i, j in zip(rows, cols)])
        step = self._langevin_step_size(
            (weight * score**2).sum(-1), (weight * noise**2).sum(-1), snr, max_step_size
        )
        step = step * self.sde.signal_ratio(t, self._earlier_time(t, delta_t))
        values = self._encode(batch, cell)
        values = values + (step * score + torch.sqrt(2 * step) * noise) / scale
        corrected, _ = symmetrize_cell(self._decode(batch, values, cell), self.dof)
        batch.cell = torch.where(mobile.view(-1, 1, 1), corrected, cell).reshape(-1, 3)
        return batch

    def probability_flow_step(
        self, batch: AtomsGraph, delta_t: torch.Tensor
    ) -> AtomsGraph:
        """Euler step of the probability-flow ODE."""
        return self._step(batch, delta_t, 0.5, noise=False)

    def _loss(self, batch: AtomsGraph) -> torch.Tensor:
        """Squared error over the free matrix entries, per atom in the batch.

        Dividing by the number of atoms rather than graphs puts this on the
        scale of the per-atom losses.  MatterGen averages over the 9 entries
        here and over xyz for positions; both are sums in AGeDi, so equal
        weights favour the cell by a factor of 3 compared with MatterGen.
        """
        score = batch["cell_score"]
        if self.is_frozen:
            return 0.0 * score.sum()
        rows, cols = free_components(self.dof)
        # Off-diagonal entries appear twice in the matrix.
        weight = torch.tensor(
            [1.0 if i == j else 2.0 for i, j in zip(rows, cols)],
            dtype=score.dtype,
            device=score.device,
        )
        error = (score[:, rows, cols] - batch["cell_noise"]) ** 2
        return (weight * error).sum() / batch.n_atoms.sum()

    def forward_marginal(self, batch: AtomsGraph, ref: torch.Tensor) -> torch.Tensor:
        """Sample ``q(cell_t | cell_0=ref)``, in the shape of ``batch.cell``."""
        if self.is_frozen:
            return ref
        base, _ = symmetrize_cell(ref.view(-1, 3, 3), self.dof)
        clean = self._encode(batch, base)
        t = self._graph_time(batch, batch.time).expand_as(clean)
        w = self.distribution.get_callable(batch)
        noised = self.sde.transition_kernel(clean, t, w)
        return self._decode(batch, noised, base).reshape(-1, 3)

    def renoise(
        self,
        batch: AtomsGraph,
        current: torch.Tensor,
        t_from: torch.Tensor,
        t_to: torch.Tensor,
    ) -> torch.Tensor:
        """Forward step of the SDE from ``t_from`` to ``t_to``."""
        if self.is_frozen:
            return current
        cell = current.view(-1, 3, 3)
        values = self._encode(batch, cell)
        noised = self.sde.forward_transition(
            values,
            self._graph_time(batch, t_from).expand_as(values),
            self._graph_time(batch, t_to).expand_as(values),
            self.distribution.get_callable(batch),
        )
        return self._decode(batch, noised, cell).reshape(-1, 3)
