"""GemNet-dT: directional message passing with two-hop (triplet) interactions.

Implemented from the architecture in Gasteiger, Becker and Günnemann, "GemNet:
Universal Directional Graph Neural Networks for Molecules", NeurIPS 2021
(https://arxiv.org/abs/2106.08903).  This is the triplets-only variant with
direct, non-conservative vector outputs ("GemNet-dT"), the one used as denoiser
by CDVAE and MatterGen.

Deviations from the reference implementation:

* The reference divides every sum by a scaling factor fitted to data for one
  particular set of layer sizes.  Such factors cannot be shipped for arbitrary
  sizes, so sums over neighbours are divided by ``sqrt(avg_num_neighbors)``.
* The per-edge vector outputs keep ``n_atom_basis`` channels and are summed
  onto the atoms inside the backbone; the score head then combines the channels.
  This keeps the output a per-atom representation.
* The energy branch of the output blocks is left out, as nothing reads it.
* MatterGen always gives the edges their angles to the lattice vectors.  Here
  that is part of the option ``lattice``, used when the cell is generated.  For a
  fixed cell it would make the output depend on the orientation of a cluster in
  its box.

As in MatterGen, the diffusion time enters through a linear layer on the atom
embeddings, see :class:`~agedi.models.input_conditioning.InputConditioning`.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from agedi.models.graph_translator import (
    CELL,
    IDX_I,
    IDX_J,
    IDX_M,
    OFFSETS,
    R,
    SCALAR,
    VECTOR,
    Z,
)
from agedi.models.input_conditioning import InputConditioning
from agedi.utils.lattice import free_components

# Symmetric tensors per atom and channel, ``(n, 6, channels)``, with the components
# in the order of ``free_components("full")``.
LATTICE = "lattice_representation"

INV_SQRT_2 = 1 / math.sqrt(2)


class ScaledSiLU(nn.Module):
    """SiLU scaled to approximately preserve the variance of its input."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the activation."""
        return F.silu(x) / 0.6


def _he_orthogonal_(weight: torch.Tensor) -> None:
    """Initialise with decorrelated rows of variance ``1 / fan_in``."""
    nn.init.orthogonal_(weight)
    with torch.no_grad():
        if weight.shape[1] > 1:
            var, mean = torch.var_mean(weight, dim=1, unbiased=True, keepdim=True)
            weight.sub_(mean).div_(torch.sqrt(var + 1e-6))
        weight.mul_(weight.shape[1] ** -0.5)


class Dense(nn.Module):
    """Linear layer without bias, optionally followed by a scaled SiLU."""

    def __init__(self, n_in: int, n_out: int, activation: bool = True) -> None:
        """Initialise the layer."""
        super().__init__()
        self.linear = nn.Linear(n_in, n_out, bias=False)
        _he_orthogonal_(self.linear.weight)
        self.activation = ScaledSiLU() if activation else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer."""
        return self.activation(self.linear(x))


def limit_features(x: torch.Tensor) -> torch.Tensor:
    """Smoothly bound the root mean square of features ``(n, channels)`` by one."""
    return x / (1 + x.square().mean(-1, keepdim=True)).sqrt()


class ResidualLayer(nn.Module):
    """Two dense layers with a variance-preserving skip connection."""

    def __init__(self, units: int) -> None:
        """Initialise the layer."""
        super().__init__()
        self.mlp = nn.Sequential(Dense(units, units), Dense(units, units))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer."""
        return (x + self.mlp(x)) * INV_SQRT_2


def _residual_stack(n: int, units: int) -> nn.Sequential:
    return nn.Sequential(*[ResidualLayer(units) for _ in range(n)])


class PolynomialEnvelope(nn.Module):
    """Polynomial that goes smoothly to zero at the cutoff."""

    def __init__(self, cutoff: float, exponent: int = 5) -> None:
        """Initialise the envelope for *cutoff* in Å."""
        super().__init__()
        self.p = exponent
        self.a = -(self.p + 1) * (self.p + 2) / 2
        self.b = self.p * (self.p + 2)
        self.c = -self.p * (self.p + 1) / 2
        self.register_buffer("cutoff", torch.tensor([float(cutoff)]))

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        """Return the envelope at *distance*."""
        x = distance / self.cutoff
        value = (
            1
            + self.a * x**self.p
            + self.b * x ** (self.p + 1)
            + self.c * x ** (self.p + 2)
        )
        return torch.where(x < 1, value, torch.zeros_like(x))


class RadialBasis(nn.Module):
    """Gaussians on ``[0, cutoff]`` times the envelope."""

    def __init__(self, n_rbf: int, envelope: PolynomialEnvelope) -> None:
        """Initialise *n_rbf* equidistant Gaussians."""
        super().__init__()
        self.envelope = envelope
        centers = torch.linspace(0, 1, n_rbf)
        self.register_buffer("centers", centers)
        self.coeff = -0.5 * (n_rbf - 1) ** 2 if n_rbf > 1 else -0.5

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        """Expand *distance* of shape ``(n,)`` to ``(n, n_rbf)``."""
        x = (distance / self.envelope.cutoff).unsqueeze(-1) - self.centers
        return self.envelope(distance).unsqueeze(-1) * torch.exp(self.coeff * x**2)


def legendre(cos_angle: torch.Tensor, n: int) -> torch.Tensor:
    """Return the normalised Legendre polynomials ``Y_l0`` for ``l < n``."""
    p = [torch.ones_like(cos_angle), cos_angle]
    for k in range(1, n - 1):
        p.append(((2 * k + 1) * cos_angle * p[k] - k * p[k - 1]) / (k + 1))
    norm = [math.sqrt((2 * k + 1) / (4 * math.pi)) for k in range(n)]
    return torch.stack([c * v for c, v in zip(norm, p[:n])], dim=-1)


def _scatter_sum(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    return src.new_zeros((n, *src.shape[1:])).index_add_(0, index, src)


def reverse_edges(
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
    shifts: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find, for every edge ``i -> j``, the opposite edge ``j -> i``.

    Between two atoms there can be several edges to different periodic images;
    the opposite edge is the one with the opposite lattice translation.

    Parameters
    ----------
    idx_i, idx_j : torch.Tensor
        Atom indices of the edges, shape ``(n_edges,)``.
    shifts : torch.Tensor
        Integer lattice translations of the edges, shape ``(n_edges, 3)``.

    Returns
    -------
    reverse : torch.Tensor
        Index of the opposite edge (arbitrary where there is none).
    found : torch.Tensor
        Boolean mask of the edges that have an opposite edge.
    """
    n_edges = idx_i.shape[0]
    if n_edges == 0:
        return idx_i, torch.zeros_like(idx_i, dtype=torch.bool)

    forward = torch.cat([idx_i.unsqueeze(1), idx_j.unsqueeze(1), shifts], dim=1)
    backward = torch.cat([idx_j.unsqueeze(1), idx_i.unsqueeze(1), -shifts], dim=1)
    # Number the distinct (i, j, shift) rows, then look the backward rows up.
    _, ids = torch.unique(torch.cat([forward, backward]), dim=0, return_inverse=True)
    position = ids.new_full((2 * n_edges,), -1)
    position[ids[:n_edges]] = torch.arange(n_edges, device=ids.device)
    reverse = position[ids[n_edges:]]
    return reverse.clamp(min=0), reverse >= 0


def edge_triplets(
    idx_i: torch.Tensor, n_atoms: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """List all ordered pairs of distinct edges that share their atom ``i``.

    Parameters
    ----------
    idx_i : torch.Tensor
        Atom that each edge points to, shape ``(n_edges,)``, in any order.
    n_atoms : int
        Number of atoms in the batch.

    Returns
    -------
    edge_out, edge_in : torch.Tensor
        Edge that receives and edge that sends, each of shape ``(n_triplets,)``.
    """
    device = idx_i.device
    order = torch.argsort(idx_i, stable=True)
    degree = torch.bincount(idx_i, minlength=n_atoms)
    start = torch.cumsum(degree, 0) - degree

    # Every edge is paired with all `degree` edges of its atom i.
    n_pairs = degree[idx_i]
    edge_out = torch.repeat_interleave(torch.arange(len(idx_i), device=device), n_pairs)
    first = torch.cumsum(n_pairs, 0) - n_pairs
    within = torch.arange(len(edge_out), device=device) - first[edge_out]
    edge_in = order[start[idx_i[edge_out]] + within]

    distinct = edge_out != edge_in
    return edge_out[distinct], edge_in[distinct]


class TripletInteraction(nn.Module):
    """Update edge embeddings from the other edges at the same atom."""

    def __init__(
        self,
        emb_edge: int,
        emb_trip: int,
        emb_rbf: int,
        emb_cbf: int,
        n_rbf: int,
        n_spherical: int,
    ) -> None:
        """Initialise the interaction."""
        super().__init__()
        self.down = Dense(emb_edge, emb_trip)
        self.rbf_in = Dense(emb_rbf, emb_trip, activation=False)
        # Radial part of the circular basis, separately for every angular order.
        self.radial = nn.Parameter(torch.empty(n_spherical, n_rbf, emb_cbf))
        for weight in self.radial:
            _he_orthogonal_(weight.data)
        self.bilinear = nn.Parameter(torch.empty(emb_trip, emb_cbf, emb_trip))
        for weight in self.bilinear:
            _he_orthogonal_(weight.data)
        self.up_out = Dense(emb_trip, emb_edge)
        self.up_reverse = Dense(emb_trip, emb_edge)

    def forward(
        self,
        m: torch.Tensor,
        rbf: torch.Tensor,
        rbf_emb: torch.Tensor,
        angular: torch.Tensor,
        triplets: Tuple[torch.Tensor, torch.Tensor],
        reverse: Tuple[torch.Tensor, torch.Tensor],
        scale_edge: torch.Tensor,
    ) -> torch.Tensor:
        """Return the triplet messages for every edge."""
        edge_out, edge_in = triplets
        x = self.down(m) * self.rbf_in(rbf_emb)
        # Sum over incoming edges first: (n_edges, n_spherical, emb_trip).
        x = _scatter_sum(
            angular.unsqueeze(-1) * x[edge_in].unsqueeze(1), edge_out, m.shape[0]
        )
        radial = torch.einsum("er,src->esc", rbf, self.radial)
        x = torch.einsum("esc,est->ect", radial, x)
        x = torch.einsum("ect,tcu->eu", x, self.bilinear) * scale_edge

        # Also pass the message to the opposite edge, which keeps the embeddings
        # of i -> j and j -> i coupled.
        index, found = reverse
        x_reverse = self.up_reverse(x)[index] * found.unsqueeze(-1)
        return (self.up_out(x) + x_reverse) * INV_SQRT_2


class AtomUpdate(nn.Module):
    """Aggregate edge embeddings on the atoms."""

    def __init__(self, emb_atom: int, emb_edge: int, emb_rbf: int) -> None:
        """Initialise the block."""
        super().__init__()
        self.rbf = Dense(emb_rbf, emb_edge, activation=False)
        self.mlp = nn.Sequential(Dense(emb_edge, emb_atom), *_residual_stack(3, emb_atom))

    def forward(
        self, m: torch.Tensor, rbf_emb: torch.Tensor, idx_i: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        """Return the atom updates."""
        x = _scatter_sum(m * self.rbf(rbf_emb), idx_i, scale.shape[0])
        return self.mlp(x * scale)


class EdgeEmbedding(nn.Module):
    """Combine the embeddings of an edge and its two atoms."""

    def __init__(self, emb_atom: int, n_edge_in: int, emb_edge: int) -> None:
        """Initialise the block."""
        super().__init__()
        self.dense = Dense(2 * emb_atom + n_edge_in, emb_edge)

    def forward(
        self,
        h: torch.Tensor,
        edge: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
    ) -> torch.Tensor:
        """Return the new edge embeddings."""
        return self.dense(torch.cat([h[idx_j], h[idx_i], edge], dim=-1))


class InteractionBlock(nn.Module):
    """One GemNet-T interaction block."""

    def __init__(
        self,
        emb: int,
        emb_trip: int,
        emb_rbf: int,
        emb_cbf: int,
        n_rbf: int,
        n_spherical: int,
    ) -> None:
        """Initialise the block."""
        super().__init__()
        self.skip = Dense(emb, emb)
        self.triplet = TripletInteraction(
            emb, emb_trip, emb_rbf, emb_cbf, n_rbf, n_spherical
        )
        self.before_skip = _residual_stack(1, emb)
        self.after_skip = _residual_stack(1, emb)
        self.atom_update = AtomUpdate(emb, emb, emb_rbf)
        self.concat = EdgeEmbedding(emb, emb, emb)
        self.residual_m = _residual_stack(1, emb)

    def forward(
        self,
        h: torch.Tensor,
        m: torch.Tensor,
        rbf: torch.Tensor,
        rbf_emb: torch.Tensor,
        angular: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        triplets: Tuple[torch.Tensor, torch.Tensor],
        reverse: Tuple[torch.Tensor, torch.Tensor],
        scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the updated atom and edge embeddings."""
        x = self.triplet(m, rbf, rbf_emb, angular, triplets, reverse, scale[idx_i])
        x = self.before_skip((self.skip(m) + x) * INV_SQRT_2)
        m = self.after_skip((m + x) * INV_SQRT_2)

        h = (h + self.atom_update(m, rbf_emb, idx_i, scale)) * INV_SQRT_2
        m = (m + self.residual_m(self.concat(h, m, idx_i, idx_j))) * INV_SQRT_2
        return h, m


class EdgeOutput(nn.Module):
    """Invariant per-edge features that weight the edge directions."""

    def __init__(self, emb: int, emb_rbf: int) -> None:
        """Initialise the block."""
        super().__init__()
        self.mlp = nn.Sequential(Dense(emb, emb), *_residual_stack(3, emb))
        self.rbf = Dense(emb_rbf, emb, activation=False)

    def forward(self, m: torch.Tensor, rbf_emb: torch.Tensor) -> torch.Tensor:
        """Return the features, which vanish smoothly at the cutoff."""
        return self.mlp(m) * self.rbf(rbf_emb)


class LatticeOutput(nn.Module):
    """Invariant per-edge features for the lattice score, as in MatterGen.

    A constant factor brings the untrained cell score to the order of its target,
    the role of the fitted scaling factors in GemNet.  Without it the score starts
    about 50 times too small and training the cell takes much longer.
    """

    SCALE = 50.0

    def __init__(self, emb: int, emb_rbf: int) -> None:
        """Initialise the block."""
        super().__init__()
        self.mlp = nn.Sequential(Dense(emb, emb), Dense(emb, emb, activation=False))
        self.rbf = Dense(emb_rbf, emb, activation=False)

    def forward(self, m: torch.Tensor, rbf_emb: torch.Tensor) -> torch.Tensor:
        """Return the features, which vanish smoothly at the cutoff."""
        return self.SCALE * self.mlp(m) * self.rbf(rbf_emb)


class GemNet(nn.Module):
    """GemNet-dT backbone.

    Produces ``n_atom_basis`` scalar features per atom, the final atom
    embeddings, and ``n_atom_basis`` vector features per atom,
    ``v_i = sum_j f_ij * r_ij / |r_ij|``, where ``f_ij`` are the per-edge output
    features of all blocks.

    Memory and time grow with the number of triplets, i.e. with the square of
    the number of neighbours within the cutoff.

    Parameters
    ----------
    n_atom_basis : int
        Size of the atom and edge embeddings.
    n_interactions : int
        Number of interaction blocks.
    cutoff : float
        Cutoff radius in Å.
    n_rbf : int
        Number of radial basis functions.
    n_spherical : int
        Number of angular basis functions.
    emb_trip : int, optional
        Size of the embeddings inside the triplet interaction.  Defaults to
        ``n_atom_basis // 2``, the ratio used in the paper.
    emb_rbf, emb_cbf : int
        Size of the embedded radial and circular basis.
    avg_num_neighbors : float
        Typical number of neighbours.  Sums over neighbours are divided by its
        square root; it sets the scale of the activations only.
    max_z : int
        Number of element embeddings, including index 0 for masked atoms.
    conditioning_dim : int
        Total size of the conditionings, such as the diffusion time, that are mixed
        into the atom embeddings.  With 0 the backbone is not conditioned.
    lattice : bool
        Whether to add what MatterGen uses to predict the lattice: the cosines
        between edges and lattice vectors as input, and a symmetric tensor
        ``sum_j g_ij * (r_ij r_ij^T) / |r_ij|^2`` per atom and channel as output.
        ``g_ij`` are per-edge features of all blocks, separate from ``f_ij``.
        Diffusing the cell visits very dense and almost flat structures.  To keep
        training stable, sums over more than ``avg_num_neighbors`` neighbours are
        then scaled down to that number, and the embeddings are smoothly bounded
        after every block.  MatterGen instead keeps the 50 nearest neighbours.
    """

    def __init__(
        self,
        n_atom_basis: int = 128,
        n_interactions: int = 3,
        cutoff: float = 6.0,
        n_rbf: int = 128,
        n_spherical: int = 7,
        emb_trip: Optional[int] = None,
        emb_rbf: int = 16,
        emb_cbf: int = 16,
        avg_num_neighbors: float = 30.0,
        max_z: int = 101,
        conditioning_dim: int = 0,
        lattice: bool = False,
    ) -> None:
        """Initialise the backbone."""
        super().__init__()
        if emb_trip is None:
            emb_trip = max(n_atom_basis // 2, 1)
        self.n_atom_basis = n_atom_basis
        self.n_interactions = n_interactions
        self.cutoff = float(cutoff)
        self.n_rbf = n_rbf
        self.n_spherical = n_spherical
        self.emb_trip = emb_trip
        self.emb_rbf = emb_rbf
        self.emb_cbf = emb_cbf
        self.avg_num_neighbors = float(avg_num_neighbors)
        self.max_z = max_z
        self.conditioning_dim = conditioning_dim
        self.lattice = lattice
        self.sum_scale = self.avg_num_neighbors**-0.5

        self.cutoff_fn = PolynomialEnvelope(cutoff)
        self.radial_basis = RadialBasis(n_rbf, self.cutoff_fn)
        self.rbf_embedding = Dense(n_rbf, emb_rbf, activation=False)

        self.embedding = nn.Embedding(max_z, n_atom_basis)
        nn.init.uniform_(self.embedding.weight, -math.sqrt(3), math.sqrt(3))
        if conditioning_dim:
            self.conditioning = InputConditioning(n_atom_basis, conditioning_dim)
        self.edge_embedding = EdgeEmbedding(n_atom_basis, n_rbf, n_atom_basis)
        self.interactions = nn.ModuleList(
            [
                InteractionBlock(
                    n_atom_basis,
                    emb_trip,
                    emb_rbf,
                    emb_cbf,
                    n_rbf,
                    n_spherical,
                )
                for _ in range(n_interactions)
            ]
        )
        self.outputs = nn.ModuleList(
            [EdgeOutput(n_atom_basis, emb_rbf) for _ in range(n_interactions + 1)]
        )
        if lattice:
            self.lattice_angles = nn.Sequential(
                nn.Linear(n_atom_basis + 3, n_atom_basis),
                nn.ReLU(),
                nn.Linear(n_atom_basis, n_atom_basis),
            )
            self.lattice_rbf_embedding = Dense(n_rbf, emb_rbf, activation=False)
            self.lattice_outputs = nn.ModuleList(
                [
                    LatticeOutput(n_atom_basis, emb_rbf)
                    for _ in range(n_interactions + 1)
                ]
            )

    def get_hparams(self) -> Dict:
        """Return the hyperparameters needed to reconstruct this backbone."""
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            "n_atom_basis": self.n_atom_basis,
            "n_interactions": self.n_interactions,
            "cutoff": self.cutoff,
            "n_rbf": self.n_rbf,
            "n_spherical": self.n_spherical,
            "emb_trip": self.emb_trip,
            "emb_rbf": self.emb_rbf,
            "emb_cbf": self.emb_cbf,
            "avg_num_neighbors": self.avg_num_neighbors,
            "max_z": self.max_z,
            "conditioning_dim": self.conditioning_dim,
            "lattice": self.lattice,
        }

    @staticmethod
    def _lattice_translations(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the integer lattice translation of every edge."""
        offsets = batch[OFFSETS]
        # pinv instead of inverse: non-periodic structures can have a zero cell.
        inverse = torch.linalg.pinv(batch[CELL])[batch[IDX_M][batch[IDX_I]]]
        return torch.einsum("ei,eij->ej", offsets, inverse).round().long()

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute the representation and add it to *batch*."""
        idx_i, idx_j = batch[IDX_I], batch[IDX_J]
        pos = batch[R]
        n_atoms = pos.shape[0]

        edge_vec = pos[idx_j] - pos[idx_i] + batch[OFFSETS]
        distance = torch.linalg.vector_norm(edge_vec, dim=-1)
        # Noised atoms can coincide; such a pair has no direction.
        direction = edge_vec / distance.clamp(min=1e-6).unsqueeze(-1)

        with torch.no_grad():
            triplets = edge_triplets(idx_i, n_atoms)
            reverse = reverse_edges(idx_i, idx_j, self._lattice_translations(batch))

        cos_angle = (direction[triplets[0]] * direction[triplets[1]]).sum(-1)
        angular = legendre(cos_angle.clamp(-1, 1), self.n_spherical)
        rbf = self.radial_basis(distance)
        rbf_emb = self.rbf_embedding(rbf)

        scale = torch.full_like(pos[:, :1], self.sum_scale)
        if self.lattice:
            # Smooth count of the neighbours, beyond which sums turn into means.
            count = _scatter_sum(self.cutoff_fn(distance), idx_i, n_atoms)
            scale = scale / (count / self.avg_num_neighbors).clamp(min=1).unsqueeze(-1)

        h = self.embedding(batch[Z])
        if self.conditioning_dim:
            h = self.conditioning(h, batch)
        m = self.edge_embedding(h, rbf, idx_i, idx_j)
        if self.lattice:
            cell = batch[CELL][batch[IDX_M][idx_i]]
            cosines = F.cosine_similarity(direction.unsqueeze(1), cell, dim=-1)
            m = limit_features(self.lattice_angles(torch.cat([m, cosines], dim=-1)))
            lattice_rbf = self.lattice_rbf_embedding(rbf)
            lattice_features = self.lattice_outputs[0](m, lattice_rbf)
        edge_features = self.outputs[0](m, rbf_emb)
        for block, (interaction, output) in enumerate(
            zip(self.interactions, self.outputs[1:]), start=1
        ):
            h, m = interaction(
                h, m, rbf, rbf_emb, angular, idx_i, idx_j, triplets, reverse, scale
            )
            if self.lattice:
                h, m = limit_features(h), limit_features(m)
                lattice_features = lattice_features + self.lattice_outputs[block](
                    m, lattice_rbf
                )
            edge_features = edge_features + output(m, rbf_emb)

        vector = _scatter_sum(
            direction.unsqueeze(-1) * edge_features.unsqueeze(1), idx_i, n_atoms
        )
        batch[SCALAR] = h
        batch[VECTOR] = vector * scale.unsqueeze(-1)
        if self.lattice:
            rows, cols = free_components("full")
            outer = direction[:, rows] * direction[:, cols]
            batch[LATTICE] = _scatter_sum(
                outer.unsqueeze(-1) * lattice_features.unsqueeze(1), idx_i, n_atoms
            )
        return batch
