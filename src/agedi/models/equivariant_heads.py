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
from agedi.models.graph_translator import IDX_I, IDX_J, OFFSETS, R, degree_key
from agedi.models.head import Head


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
    vectors : bool
        Whether to compute vector features as well.
    """

    def __init__(
        self,
        input_dims: Sequence[int],
        hidden_dim: int,
        cutoff: float,
        n_rbf: int,
        avg_num_neighbors: float,
        vectors: bool,
    ) -> None:
        """Initialise the module."""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lmax = len(input_dims) - 1
        self.sum_scale = avg_num_neighbors**-0.5
        self.vectors = vectors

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

        # Products of degrees (l, l') to a true vector, which needs l' = l +- 1.
        self.edge_products: List[Tuple[int, int]] = []
        self.atom_products: List[Tuple[int, int]] = []
        if vectors:
            degrees = range(1, self.lmax + 1)
            self.edge_products = [(deg, k) for deg in degrees for k in (deg - 1, deg + 1)]
            self.atom_products = [(deg, deg + 1) for deg in degrees[:-1]]
        for deg, k in {*self.edge_products, *self.atom_products}:
            self.register_buffer(f"_product_{deg}_{k}", o3.wigner_3j(deg, k, 1))

        n_outputs = 1 + (1 + len(self.edge_products) if vectors else 0)
        self.edge_mlp = nn.Sequential(
            nn.Linear((2 + 2 * self.lmax) * hidden_dim + n_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_outputs * hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Number of vector channels that forward() returns.
        self.n_vectors = (2 + len(self.atom_products)) * hidden_dim if vectors else 0

    def _sum(self, messages: torch.Tensor, idx_i: torch.Tensor, n: int) -> torch.Tensor:
        total = messages.new_zeros(n, *messages.shape[1:])
        return total.index_add_(0, idx_i, messages) * self.sum_scale

    def forward(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return scalars ``(n, hidden_dim)`` and vectors ``(n, n_vectors, 3)``."""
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
            for deg in range(self.lmax + 2)
        ]

        invariants = [s[idx_i], s[idx_j], self.radial_basis(distance)]
        for deg, v in x.items():
            along_edge = torch.einsum("ncm,nm->nc", v[idx_i], harmonics[deg])
            invariants.append(along_edge)
            invariants.append(torch.einsum("ncm,nm->nc", v[idx_j], harmonics[deg]))
        envelope = self.radial_basis.envelope(distance).unsqueeze(-1)
        phi = self.edge_mlp(torch.cat(invariants, dim=-1)) * envelope
        phi = phi.split(self.hidden_dim, dim=-1)

        s = s + self.update(torch.cat([s, self._sum(phi[0], idx_i, n_atoms)], dim=-1))
        if not self.vectors:
            return s, pos.new_zeros(n_atoms, 0, 3)

        messages = phi[1].unsqueeze(-1) * direction.unsqueeze(1)
        for (deg, k), weight in zip(self.edge_products, phi[2:]):
            messages = messages + weight.unsqueeze(-1) * torch.einsum(
                "ncp,nq,pqv->ncv",
                x[deg][idx_j],
                harmonics[k],
                getattr(self, f"_product_{deg}_{k}"),
            )
        vectors = [x[1], limit_norm(self._sum(messages, idx_i, n_atoms))]
        for deg, k in self.atom_products:
            product = getattr(self, f"_product_{deg}_{k}")
            vectors.append(torch.einsum("ncp,ncq,pqv->ncv", x[deg], x[k], product))
        return s, torch.cat(vectors, dim=1)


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
    """

    _vectors: bool

    def __init__(
        self,
        input_dims: Sequence[int],
        hidden_dim: int = 64,
        cutoff: float = 6.0,
        n_rbf: int = 30,
        avg_num_neighbors: float = 30.0,
        **kwargs,
    ) -> None:
        """Initialise the head."""
        super().__init__(**kwargs)
        self.input_dims = [int(n) for n in input_dims]
        self.hidden_dim = hidden_dim
        self.cutoff = float(cutoff)
        self.n_rbf = n_rbf
        self.avg_num_neighbors = float(avg_num_neighbors)
        self.readout = EquivariantReadout(
            self.input_dims,
            hidden_dim,
            self.cutoff,
            n_rbf,
            self.avg_num_neighbors,
            vectors=self._vectors,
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
        }


class EquivariantPositionsScore(_EquivariantHead):
    """Positions score, predicted the way direct forces are.

    The score is a sum of the vectors of :class:`EquivariantReadout`, weighted by
    an MLP of its scalars.
    """

    _key = "pos"
    _vectors = True

    def __init__(self, input_dims: Sequence[int], hidden_dim: int = 64, **kwargs) -> None:
        """Initialise the head."""
        super().__init__(input_dims, hidden_dim, **kwargs)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.readout.n_vectors),
        )

    def _score(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict the positions score, shape ``(n_nodes, 3)``."""
        scalars, vectors = self.readout(batch)
        return torch.einsum("nc,ncx->nx", self.gate(scalars), vectors)


class EquivariantTypesScore(_EquivariantHead):
    """Types score: a zero-initialised linear map of the readout's scalars.

    Parameters
    ----------
    n_classes : int
        Number of atom types; must match the ``Types`` noiser.
    """

    _key = "x"
    _vectors = False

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
