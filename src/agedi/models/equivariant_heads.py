"""Score heads for backbones with equivariant features of any degree.

They are modelled on heads that predict forces directly, i.e. not as gradients of
an energy.  Like the force head of EquiformerV2, they perform one more round of
message passing, with the diffusion time as an additional input.
"""

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from agedi.models._e3nn import o3
from agedi.models.gemnet.gemnet import PolynomialEnvelope, RadialBasis
from agedi.models.graph_heads import to_fractional
from agedi.models.graph_translator import (
    CELL,
    IDX_I,
    IDX_J,
    IDX_M,
    N_ATOMS,
    OFFSETS,
    R,
    degree_key,
)
from agedi.models.head import Head
from agedi.utils.lattice import check_cell_dof


def limit_norm(x: torch.Tensor) -> torch.Tensor:
    """Smoothly bound features ``(n, channels, 2 * l + 1)``.

    Divides by ``sqrt(1 + mean_c |x_c|^2)``, which is equivariant and leaves small
    features nearly unchanged.
    """
    return x / (1 + x.square().sum(-1, keepdim=True).mean(1, keepdim=True)).sqrt()


class EquivariantReadout(nn.Module):
    r"""One round of message passing on features of all degrees.

    The features :math:`x^l` of every degree are first mapped to ``hidden_dim``
    channels.  Invariant atom features :math:`s_i` are an MLP of the (conditioned)
    scalars and of the norms of the other degrees.  Every edge gets coefficients

    .. math::
        \phi_{ij} = \mathrm{MLP}(s_i, s_j, \mathrm{rbf}(r_{ij}),
            x_i^l \cdot Y^l(\hat r_{ij}), x_j^l \cdot Y^l(\hat r_{ij}))

    from which atom :math:`i` receives the scalars :math:`\phi_{ij}` and the
    vectors

    .. math::
        \sum_j \phi_{ij} \hat r_{ij}
            + \phi'_{ij} \left(x_j^l \otimes Y^{l \pm 1}(\hat r_{ij})\right)^{1}

    with the Clebsch-Gordan product to degree one.  The first term is the usual
    direct force along the edges; the second can also point elsewhere.

    With ``degree=2`` the vectors are replaced by symmetric traceless tensors, in
    the same way: :math:`Y^2(\hat r_{ij})` takes the place of :math:`\hat r_{ij}`,
    and the products go to degree two.

    Parameters
    ----------
    input_dims : Sequence[int]
        Number of input channels of the degrees 0, 1, ..., the first including the
        conditioning.
    hidden_dim : int
        Number of channels.
    cutoff : float
        Neighbour-list cutoff in Å, at which messages vanish smoothly.
    n_rbf : int
        Number of radial basis functions.
    avg_num_neighbors : float
        Typical number of neighbours; sums are divided by its square root.
    degree : int
        Degree of the features to compute besides the scalars: 1, 2, or 0 for none.
    bound_sums : bool
        Whether to scale sums over more than ``avg_num_neighbors`` neighbours down
        to that number.  Meant for diffusion of the cell, which visits very dense
        structures.
    """

    def __init__(
        self,
        input_dims: Sequence[int],
        hidden_dim: int,
        cutoff: float,
        n_rbf: int,
        avg_num_neighbors: float,
        degree: int,
        bound_sums: bool = False,
    ) -> None:
        """Initialise the module."""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lmax = len(input_dims) - 1
        self.sum_scale = avg_num_neighbors**-0.5
        self.avg_num_neighbors = avg_num_neighbors
        self.degree = degree
        self.bound_sums = bound_sums

        self.radial_basis = RadialBasis(n_rbf, PolynomialEnvelope(cutoff))
        self.linear = nn.ModuleList(
            [nn.Linear(n, hidden_dim, bias=False) for n in input_dims[1:]]
        )
        self.embedding = nn.Sequential(
            nn.Linear(input_dims[0] + self.lmax * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Products of degrees (l, l') to the output degree.  An odd sum of the three
        # degrees would give features that change sign under inversion.
        self.edge_products: List[Tuple[int, int]] = []
        self.atom_products: List[Tuple[int, int]] = []
        if degree:
            self.edge_products = [
                (deg, k)
                for deg in range(1, self.lmax + 1)
                for k in range(abs(deg - degree), deg + degree + 1, 2)
            ]
            self.atom_products = [
                (deg, k) for deg, k in self.edge_products if deg <= k <= self.lmax
            ]
        for deg, k in self.edge_products:
            self.register_buffer(f"_product_{deg}_{k}", o3.wigner_3j(deg, k, degree))

        n_outputs = 1 + (1 + len(self.edge_products) if degree else 0)
        self.edge_mlp = nn.Sequential(
            nn.Linear((2 + 2 * self.lmax) * hidden_dim + n_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_outputs * hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Number of channels of the output degree that forward() returns.
        n_own = 1 if degree <= self.lmax else 0
        n_tensors = n_own + 1 + len(self.atom_products) if degree else 0
        self.n_tensors = n_tensors * hidden_dim

    def _scale(self, envelope: torch.Tensor, idx_i: torch.Tensor, n: int) -> torch.Tensor:
        """Return the factor ``(n, 1)`` for sums over the neighbours."""
        scale = envelope.new_full((n, 1), self.sum_scale)
        if self.bound_sums:
            count = torch.zeros_like(scale).index_add_(0, idx_i, envelope)
            scale = scale / (count / self.avg_num_neighbors).clamp(min=1)
        return scale

    @staticmethod
    def _sum(
        messages: torch.Tensor, idx_i: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        total = messages.new_zeros(scale.shape[0], *messages.shape[1:])
        total = total.index_add_(0, idx_i, messages)
        return total * scale.view(-1, *[1] * (messages.dim() - 1))

    def forward(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return scalars ``(n, hidden_dim)`` and tensors ``(n, n_tensors, 2 l + 1)``."""
        idx_i, idx_j = batch[IDX_I], batch[IDX_J]
        pos = batch[R]
        n_atoms = pos.shape[0]

        # (n_atoms, hidden_dim, 2 * l + 1) for l >= 1
        x = {
            deg: limit_norm(linear(batch[degree_key(deg)]).transpose(1, 2))
            for deg, linear in enumerate(self.linear, start=1)
        }
        norms = [v.square().sum(-1) for v in x.values()]
        s = self.embedding(torch.cat([batch[degree_key(0)], *norms], dim=-1))

        edge_vec = pos[idx_j] - pos[idx_i] + batch[OFFSETS]
        distance = torch.linalg.vector_norm(edge_vec, dim=-1)
        # Noised atoms can coincide; such a pair has no direction.
        direction = edge_vec / distance.clamp(min=1e-6).unsqueeze(-1)
        harmonics = [
            o3.spherical_harmonics(deg, direction, normalize=False, normalization="component")
            for deg in range(self.lmax + max(self.degree, 1) + 1)
        ]

        invariants = [s[idx_i], s[idx_j], self.radial_basis(distance)]
        for deg, v in x.items():
            along_edge = torch.einsum("ncm,nm->nc", v[idx_i], harmonics[deg])
            invariants.append(along_edge)
            invariants.append(torch.einsum("ncm,nm->nc", v[idx_j], harmonics[deg]))
        envelope = self.radial_basis.envelope(distance).unsqueeze(-1)
        phi = self.edge_mlp(torch.cat(invariants, dim=-1)) * envelope
        phi = phi.split(self.hidden_dim, dim=-1)

        scale = self._scale(envelope, idx_i, n_atoms)
        s = s + self.update(torch.cat([s, self._sum(phi[0], idx_i, scale)], dim=-1))
        if not self.degree:
            return s, pos.new_zeros(n_atoms, 0, 1)

        along = direction
        if self.degree > 1:
            along = harmonics[self.degree] / (2 * self.degree + 1) ** 0.5
        messages = phi[1].unsqueeze(-1) * along.unsqueeze(1)
        for (deg, k), weight in zip(self.edge_products, phi[2:]):
            messages = messages + weight.unsqueeze(-1) * torch.einsum(
                "ncp,nq,pqv->ncv",
                x[deg][idx_j],
                harmonics[k],
                getattr(self, f"_product_{deg}_{k}"),
            )
        tensors = [x[self.degree]] if self.degree in x else []
        tensors.append(limit_norm(self._sum(messages, idx_i, scale)))
        for deg, k in self.atom_products:
            product = getattr(self, f"_product_{deg}_{k}")
            tensors.append(torch.einsum("ncp,ncq,pqv->ncv", x[deg], x[k], product))
        return s, torch.cat(tensors, dim=1)


class _EquivariantHead(Head):
    """Base of the heads on top of :class:`EquivariantReadout`.

    Parameters
    ----------
    input_dims : Sequence[int]
        Number of input channels of the degrees 0, 1, ..., the first including the
        conditioning.
    hidden_dim : int
        Number of channels inside the head.
    cutoff : float
        Neighbour-list cutoff in Å.
    n_rbf : int
        Number of radial basis functions.
    avg_num_neighbors : float
        Typical number of neighbours; sums are divided by its square root.
    bound_sums : bool
        Whether to bound sums in dense structures, see :class:`EquivariantReadout`.
    """

    _degree: int

    def __init__(
        self,
        input_dims: Sequence[int],
        hidden_dim: int = 64,
        cutoff: float = 6.0,
        n_rbf: int = 30,
        avg_num_neighbors: float = 30.0,
        bound_sums: bool = False,
        **kwargs,
    ) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dims = [int(n) for n in input_dims]
        self.hidden_dim = hidden_dim
        self.cutoff = float(cutoff)
        self.n_rbf = n_rbf
        self.avg_num_neighbors = float(avg_num_neighbors)
        self.bound_sums = bound_sums
        self.readout = EquivariantReadout(
            self.input_dims,
            hidden_dim,
            self.cutoff,
            n_rbf,
            self.avg_num_neighbors,
            degree=self._degree,
            bound_sums=bound_sums,
        )

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {
            **super().get_hparams(),
            "input_dims": self.input_dims,
            "hidden_dim": self.hidden_dim,
            "cutoff": self.cutoff,
            "n_rbf": self.n_rbf,
            "avg_num_neighbors": self.avg_num_neighbors,
            "bound_sums": self.bound_sums,
        }


class EquivariantPositionsScore(_EquivariantHead):
    """Positions score, predicted the way direct forces are.

    The score is a sum of the vectors of :class:`EquivariantReadout`, weighted by
    an MLP of its scalars.
    """

    _key = "pos"
    _degree = 1

    def __init__(self, input_dims: Sequence[int], hidden_dim: int = 64, **kwargs) -> None:
        """Initialise the head."""
        super().__init__(input_dims, hidden_dim, **kwargs)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.readout.n_tensors),
        )

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the positions score, shape ``(n_nodes, 3)``."""
        scalars, vectors = self.readout(batch)
        return torch.einsum("nc,ncx->nx", self.gate(scalars), vectors)


class EquivariantFractionalPositionsScore(EquivariantPositionsScore):
    """Fractional positions score: the same vectors, divided by the cell."""

    _key = "frac"

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the fractional score, shape ``(n_nodes, 3)``."""
        return to_fractional(super()._score(batch), batch)


class EquivariantCellScore(_EquivariantHead):
    r"""Cell score, predicted the way direct stresses are.

    The output is a symmetric matrix per structure, the sum of two terms:

    * The mean over the atoms of a symmetric tensor.  Its traceless part combines
      the degree-two features of :class:`EquivariantReadout`, its trace is an MLP of
      the scalars.
    * :math:`a I + b S + c S^2 / \sqrt{1 + |S|^2}`, where :math:`S` is the cell
      divided by :math:`n^{1/3}` for *n* atoms (:math:`n^{1/2}` if only **a** and
      **b** are generated), and *a*, *b* and *c* are functions of the invariants of
      :math:`S` and of the mean atom features.  Up to the choice of these
      functions, this is the most general symmetric tensor that :math:`S` can give.
      Atom features alone do not see the cell, and have nothing to go by once it
      has grown so much that no atoms are within the cutoff.

    The cell must be symmetric, as :class:`~agedi.diffusion.noisers.Cell` makes it.
    This fixes the orientation of the structure, so that rotated copies of a training
    structure are identical by the time they reach the model.

    Parameters
    ----------
    dof : str
        Free cell components, as for :class:`~agedi.diffusion.noisers.Cell`.
    """

    _key = "cell"
    _degree = 2

    def __init__(
        self,
        input_dims: Sequence[int],
        hidden_dim: int = 64,
        dof: str = "full",
        **kwargs,
    ) -> None:
        """Initialise the head."""
        super().__init__(input_dims, hidden_dim, **kwargs)
        self.dof = check_cell_dof(dof)
        # Weights of the tensors, and the trace.
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.readout.n_tensors + 1),
        )
        # Pooled scalars, three bounded invariants of S and its size.
        self.cell_net = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        # Degree two as symmetric traceless matrices; r maps to r r^T - 1/3.
        self.register_buffer("_to_matrix", o3.wigner_3j(1, 1, 2) * (10 / 3) ** 0.5)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {**super().get_hparams(), "dof": self.dof}

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict a symmetric matrix of shape ``(n_graphs, 3, 3)``."""
        scalars, tensors = self.readout(batch)
        weights, trace = self.gate(scalars).split([tensors.shape[1], 1], dim=-1)
        per_atom = torch.einsum("nc,ncm->nm", weights, tensors)

        cell, graph = batch[CELL], batch[IDX_M]
        n_atoms = batch[N_ATOMS].view(-1, 1).to(scalars.dtype)

        def mean(x: torch.Tensor) -> torch.Tensor:
            return x.new_zeros(len(cell), x.shape[1]).index_add(0, graph, x) / n_atoms

        identity = torch.eye(3, dtype=cell.dtype, device=cell.device)
        power = 1 / 3
        if self.dof == "inplane":
            identity[2, 2] = 0
            power = 1 / 2
        matrix = torch.einsum("gm,abm->gab", mean(per_atom), self._to_matrix)
        matrix = matrix + mean(trace).unsqueeze(-1) * identity

        s = identity @ cell @ identity / (n_atoms**power).unsqueeze(-1)
        s = 0.5 * (s + s.transpose(1, 2))
        size = (1 + s.square().sum((1, 2))).sqrt().view(-1, 1, 1)
        unit = s / size
        unit2 = unit @ unit
        invariants = [
            torch.einsum("gaa->g", unit),
            torch.einsum("gaa->g", unit2),
            torch.einsum("gab,gba->g", unit2, unit),
            size.view(-1).log(),
        ]
        a, b, c = self.cell_net(
            torch.cat([mean(scalars), torch.stack(invariants, dim=-1)], dim=-1)
        ).view(-1, 3, 1, 1).unbind(1)
        return matrix + a * identity + b * s + c * (unit2 * size)


class EquivariantTypesScore(_EquivariantHead):
    """Types score: a zero-initialised linear map of the readout's scalars.

    Parameters
    ----------
    n_classes : int
        Number of atom types; must match the ``Types`` noiser.
    """

    _key = "x"
    _degree = 0

    def __init__(
        self,
        input_dims: Sequence[int],
        hidden_dim: int = 64,
        n_classes: int = 100,
        **kwargs,
    ) -> None:
        """Initialise the head."""
        super().__init__(input_dims, hidden_dim, **kwargs)
        self.n_classes = n_classes
        self.net = nn.Linear(hidden_dim, n_classes)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this head."""
        return {**super().get_hparams(), "n_classes": self.n_classes}

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the types score, shape ``(n_nodes, n_classes)``."""
        return self.net(self.readout(batch)[0])
