"""The denoiser network of MatterGen (Zeni et al., Nature 2025).

A port of MatterGen's ``GemNetT`` that computes the same numbers with the same
weights; see LICENSE in this directory.  Parameters keep their original names.  It
differs from :class:`~agedi.models.gemnet.GemNet` in the details of the triplet
interaction, the fitted scaling factors, the angles between edges and lattice
vectors, the lattice output and the neighbour graph.

Not ported: the energy branch of the output blocks, which MatterGen computes but
never uses.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from agedi.models.gemnet.gemnet import (
    INV_SQRT_2,
    Dense,
    edge_triplets,
    legendre,
)
from agedi.models.graph_translator import (
    CELL,
    CONDITIONING,
    N_ATOMS,
    R,
    SCALAR,
    VECTOR,
    Z,
)
from agedi.models.mattergen.graph import capped_edges, symmetric_edges
from agedi.models.radial import PolynomialEnvelope, RadialBasis

#: Key of the network's lattice output, a symmetric matrix per graph.
LATTICE = "lattice_output"


class ScalingFactor(nn.Module):
    """Multiply by a constant that comes with the weights and is not trained."""

    def __init__(self) -> None:
        """Initialise the factor to one."""
        super().__init__()
        self.register_buffer("scale_factor", torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale *x*."""
        return x * self.scale_factor


class ResidualLayer(nn.Module):
    """Two dense layers with a skip connection."""

    def __init__(self, units: int) -> None:
        """Initialise the layer."""
        super().__init__()
        self.dense_mlp = nn.Sequential(Dense(units, units), Dense(units, units))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer."""
        return (x + self.dense_mlp(x)) * INV_SQRT_2


def _mlp(n_in: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(Dense(n_in, n_out), *[ResidualLayer(n_out) for _ in range(3)])


def _sum(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    return src.new_zeros((n, *src.shape[1:])).index_add_(0, index, src)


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
        source: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Return the new edge embeddings."""
        return self.dense(torch.cat([h[source], h[target], edge], dim=-1))


class _Weight(nn.Module):
    """A bare three-dimensional weight, named as in MatterGen."""

    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(shape))
        # Unit variance of the output for independent inputs.
        nn.init.normal_(self.weight, std=(shape[0] * shape[1]) ** -0.5)


class TripletInteraction(nn.Module):
    """Update edge embeddings from the other edges at the same atom."""

    def __init__(self, emb: int, emb_trip: int, emb_rbf: int, emb_cbf: int) -> None:
        """Initialise the interaction."""
        super().__init__()
        self.dense_ba = Dense(emb, emb)
        self.mlp_rbf = Dense(emb_rbf, emb, activation=False)
        self.scale_rbf = ScalingFactor()
        self.mlp_cbf = _Weight(emb_trip, emb_cbf, emb_trip)
        self.scale_cbf_sum = ScalingFactor()
        self.down_projection = Dense(emb, emb_trip)
        self.up_projection_ca = Dense(emb_trip, emb)
        self.up_projection_ac = Dense(emb_trip, emb)

    def forward(
        self,
        m: torch.Tensor,
        rbf: torch.Tensor,
        radial: torch.Tensor,
        angular: torch.Tensor,
        triplets: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Return the triplet messages for every edge."""
        edge_out, edge_in = triplets
        x = self.down_projection(self.scale_rbf(self.dense_ba(m) * self.mlp_rbf(rbf)))
        x = _sum(angular.unsqueeze(-1) * x[edge_in].unsqueeze(1), edge_out, m.shape[0])
        x = torch.einsum("esc,est->ect", radial, x)
        x = self.scale_cbf_sum(torch.einsum("ect,tcu->eu", x, self.mlp_cbf.weight))
        # The opposite edges are in the other half of the list.
        opposite = torch.roll(self.up_projection_ac(x), m.shape[0] // 2, dims=0)
        return (self.up_projection_ca(x) + opposite) * INV_SQRT_2


class AtomUpdate(nn.Module):
    """Aggregate edge embeddings on the atoms."""

    def __init__(self, emb: int, emb_rbf: int) -> None:
        """Initialise the block."""
        super().__init__()
        self.dense_rbf = Dense(emb_rbf, emb, activation=False)
        self.scale_sum = ScalingFactor()
        self.layers = _mlp(emb, emb)

    def forward(
        self, m: torch.Tensor, rbf: torch.Tensor, target: torch.Tensor, n_atoms: int
    ) -> torch.Tensor:
        """Return the atom updates."""
        return self.layers(
            self.scale_sum(_sum(m * self.dense_rbf(rbf), target, n_atoms))
        )


class InteractionBlock(nn.Module):
    """One interaction block."""

    def __init__(self, emb: int, emb_trip: int, emb_rbf: int, emb_cbf: int) -> None:
        """Initialise the block."""
        super().__init__()
        self.dense_ca = Dense(emb, emb)
        self.trip_interaction = TripletInteraction(emb, emb_trip, emb_rbf, emb_cbf)
        self.layers_before_skip = nn.Sequential(ResidualLayer(emb))
        self.layers_after_skip = nn.Sequential(ResidualLayer(emb), ResidualLayer(emb))
        self.atom_update = AtomUpdate(emb, emb_rbf)
        self.concat_layer = EdgeEmbedding(emb, emb, emb)
        self.residual_m = nn.Sequential(ResidualLayer(emb))

    def forward(
        self,
        h: torch.Tensor,
        m: torch.Tensor,
        rbf_triplet: torch.Tensor,
        rbf_atom: torch.Tensor,
        radial: torch.Tensor,
        angular: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
        triplets: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the updated atom and edge embeddings."""
        x = self.trip_interaction(m, rbf_triplet, radial, angular, triplets)
        x = self.layers_before_skip((self.dense_ca(m) + x) * INV_SQRT_2)
        m = self.layers_after_skip((m + x) * INV_SQRT_2)
        h = (h + self.atom_update(m, rbf_atom, target, len(h))) * INV_SQRT_2
        x = self.residual_m(self.concat_layer(h, m, source, target))
        return h, (m + x) * INV_SQRT_2


class ForceOutput(nn.Module):
    """One number per edge, the weight of its direction in the positions output."""

    def __init__(self, emb: int, emb_rbf: int) -> None:
        """Initialise the block."""
        super().__init__()
        self.seq_forces = _mlp(emb, emb)
        self.dense_rbf_F = Dense(emb_rbf, emb, activation=False)
        self.scale_rbf_F = ScalingFactor()
        self.out_forces = Dense(emb, 1, activation=False)

    def forward(self, m: torch.Tensor, rbf: torch.Tensor) -> torch.Tensor:
        """Return the weights, shape ``(n_edges, 1)``."""
        return self.out_forces(
            self.scale_rbf_F(self.seq_forces(m) * self.dense_rbf_F(rbf))
        )


class LatticeOutput(nn.Module):
    """One number per edge, its weight in the lattice output."""

    def __init__(self, emb: int, emb_rbf: int) -> None:
        """Initialise the block."""
        super().__init__()
        self.mlp = nn.Sequential(Dense(emb, emb), Dense(emb, emb, activation=False))
        self.dense_rbf_F = Dense(emb_rbf, emb, activation=False)
        self.out_forces = Dense(emb, 1, activation=False)

    def forward(self, m: torch.Tensor, rbf: torch.Tensor) -> torch.Tensor:
        """Return the weights, shape ``(n_edges, 1)``."""
        return self.out_forces(self.mlp(m) * self.dense_rbf_F(rbf))


class MatterGenGemNet(nn.Module):
    """MatterGen's GemNet-dT denoiser.

    Adds to the batch the final atom embeddings as scalar features, the positions
    output as a single vector channel, and the lattice output, a symmetric matrix per
    graph.  Both outputs approximate the *score* times the standard deviation, i.e.
    minus the added unit noise, where AGeDi predicts plus the noise.  The heads in
    :mod:`agedi.models.mattergen.heads` convert them.

    The network is only meaningful for structures that are periodic in three
    directions, and it expects the cell as a symmetric matrix, which is how
    :class:`~agedi.diffusion.noisers.Cell` represents it.

    The defaults are the sizes of the published models.

    Parameters
    ----------
    n_atom_basis : int
        Size of the atom and edge embeddings.
    n_interactions : int
        Number of interaction blocks.
    cutoff : float
        Cutoff radius in Å.
    max_neighbors : int
        Number of nearest neighbours considered per atom.
    max_images : int
        Largest number of cell images searched in each direction.
    n_rbf, n_spherical : int
        Number of radial and angular basis functions.
    emb_trip, emb_rbf, emb_cbf : int
        Size of the embeddings inside the triplet interaction and of the embedded
        radial and circular basis.
    max_z : int
        Number of element embeddings; index 0 is the masked element.
    conditioning_dim : int
        Size of the time encoding.
    """

    def __init__(
        self,
        n_atom_basis: int = 512,
        n_interactions: int = 4,
        cutoff: float = 7.0,
        max_neighbors: int = 50,
        max_images: int = 5,
        n_rbf: int = 128,
        n_spherical: int = 7,
        emb_trip: int = 64,
        emb_rbf: int = 16,
        emb_cbf: int = 16,
        max_z: int = 101,
        conditioning_dim: int = 512,
    ) -> None:
        """Initialise the network."""
        super().__init__()
        self.hparams = {
            "n_atom_basis": n_atom_basis,
            "n_interactions": n_interactions,
            "cutoff": float(cutoff),
            "max_neighbors": max_neighbors,
            "max_images": max_images,
            "n_rbf": n_rbf,
            "n_spherical": n_spherical,
            "emb_trip": emb_trip,
            "emb_rbf": emb_rbf,
            "emb_cbf": emb_cbf,
            "max_z": max_z,
            "conditioning_dim": conditioning_dim,
        }
        self.cutoff = float(cutoff)
        self.max_neighbors = max_neighbors
        self.max_images = max_images
        self.n_spherical = n_spherical
        # ScoreModel passes the time to the network input when this is positive.
        self.conditioning_dim = conditioning_dim
        emb = n_atom_basis

        self.radial_basis = RadialBasis(n_rbf, PolynomialEnvelope(cutoff))
        self.mlp_rbf3 = Dense(n_rbf, emb_rbf, activation=False)
        self.mlp_rbf_h = Dense(n_rbf, emb_rbf, activation=False)
        self.mlp_rbf_out = Dense(n_rbf, emb_rbf, activation=False)
        self.mlp_rbf_lattice = Dense(n_rbf, emb_rbf, activation=False)
        self.mlp_cbf3 = _Weight(n_spherical, n_rbf, emb_cbf)

        self.atom_emb = nn.Embedding(max_z, emb)
        self.atom_latent_emb = nn.Linear(emb + conditioning_dim, emb)
        self.edge_emb = EdgeEmbedding(emb, n_rbf, emb)
        self.angle_edge_emb = nn.Sequential(
            nn.Linear(emb + 3, emb), nn.ReLU(), nn.Linear(emb, emb)
        )
        self.int_blocks = nn.ModuleList(
            [
                InteractionBlock(emb, emb_trip, emb_rbf, emb_cbf)
                for _ in range(n_interactions)
            ]
        )
        self.out_blocks = nn.ModuleList(
            [ForceOutput(emb, emb_rbf) for _ in range(n_interactions + 1)]
        )
        self.lattice_out_blocks = nn.ModuleList(
            [LatticeOutput(emb, emb_rbf) for _ in range(n_interactions + 1)]
        )

    def get_hparams(self) -> Dict:
        """Return the hyperparameters needed to reconstruct this network."""
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            **self.hparams,
        }

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute the outputs and add them to *batch*."""
        pos, cell, size = batch[R], batch[CELL], batch[N_ATOMS]
        n_atoms, n_graphs = len(pos), len(size)
        graph = torch.repeat_interleave(torch.arange(n_graphs, device=pos.device), size)

        with torch.no_grad():
            source, target, shifts = symmetric_edges(
                *capped_edges(
                    pos, cell, size, self.cutoff, self.max_neighbors, self.max_images
                )
            )
            triplets = edge_triplets(target, n_atoms)
        edge_graph = graph[target]

        # Unit vectors from the source to the target atom.
        offsets = torch.einsum("ei,eij->ej", shifts.to(cell.dtype), cell[edge_graph])
        vectors = pos[target] - pos[source] - offsets
        distance = torch.linalg.vector_norm(vectors, dim=-1)
        direction = vectors / distance.unsqueeze(-1)

        cos_angle = (direction[triplets[0]] * direction[triplets[1]]).sum(-1)
        angular = legendre(cos_angle.clamp(-1, 1), self.n_spherical)
        rbf = self.radial_basis(distance)
        radial = torch.einsum("er,src->esc", rbf, self.mlp_cbf3.weight)
        rbf_triplet, rbf_atom = self.mlp_rbf3(rbf), self.mlp_rbf_h(rbf)
        rbf_force, rbf_lattice = self.mlp_rbf_out(rbf), self.mlp_rbf_lattice(rbf)

        h = torch.cat([self.atom_emb(batch[Z]), batch[CONDITIONING]], dim=-1)
        h = self.atom_latent_emb(h)
        m = self.edge_emb(h, rbf, source, target)
        to_lattice = F.cosine_similarity(
            direction.unsqueeze(1), cell[edge_graph], dim=-1
        )
        m = self.angle_edge_emb(torch.cat([m, to_lattice], dim=-1))

        force = self.out_blocks[0](m, rbf_force)
        strain = self.lattice_out_blocks[0](m, rbf_lattice)
        for block, out_force, out_lattice in zip(
            self.int_blocks, self.out_blocks[1:], self.lattice_out_blocks[1:]
        ):
            h, m = block(
                h, m, rbf_triplet, rbf_atom, radial, angular, source, target, triplets
            )
            force = force + out_force(m, rbf_force)
            strain = strain + out_lattice(m, rbf_lattice)

        n_edges = torch.bincount(edge_graph, minlength=n_graphs).clamp(min=1)
        outer = direction.unsqueeze(2) * direction.unsqueeze(1)
        lattice = _sum(strain.unsqueeze(-1) * outer, edge_graph, n_graphs)

        batch[SCALAR] = h
        batch[VECTOR] = _sum(force * direction, target, n_atoms).unsqueeze(-1)
        batch[LATTICE] = lattice / n_edges.view(-1, 1, 1)
        return batch
