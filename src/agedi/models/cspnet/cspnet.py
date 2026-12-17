"""CSPNet, the periodic E(3)-equivariant denoiser of DiffCSP.

Implemented from Jiao et al., "Crystal Structure Prediction by Joint
Equivariant Diffusion", NeurIPS 2023 (https://arxiv.org/abs/2309.04475).

As there, the diffusion time enters through a linear layer on the atom embeddings,
see :class:`~agedi.models.input_conditioning.InputConditioning`.
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn

from agedi.models.graph_translator import CELL, IDX_M, N_ATOMS, SCALAR, R, Z
from agedi.models.input_conditioning import InputConditioning


class _Cutoff(nn.Module):
    """Holds the neighbour-list cutoff that graphs are built with."""

    def __init__(self, cutoff: float) -> None:
        super().__init__()
        self.register_buffer("cutoff", torch.tensor([float(cutoff)]))


class FourierEmbedding(nn.Module):
    """Sine and cosine embedding of fractional differences.

    Every component has period one, which makes the network invariant to
    periodic translations of individual atoms.
    """

    def __init__(self, n_freqs: int) -> None:
        """Initialise with the frequencies ``0, ..., n_freqs - 1``."""
        super().__init__()
        self.register_buffer("freqs", torch.arange(n_freqs).float())
        self.dim = 6 * n_freqs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed *x* of shape ``(n, 3)`` as ``(n, 6 * n_freqs)``."""
        # Reduce to one period first; high frequencies amplify rounding errors.
        x = x - x.detach().round()
        angles = 2 * math.pi * (x.unsqueeze(-1) * self.freqs).flatten(1)
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


def all_pairs(n_atoms: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """List all ordered atom pairs within each graph, including self-pairs.

    Parameters
    ----------
    n_atoms : torch.Tensor
        Number of atoms of every graph, shape ``(n_graphs,)``.

    Returns
    -------
    idx_i, idx_j : torch.Tensor
        Atom indices, each of shape ``(sum(n_atoms ** 2),)``.
    """
    device = n_atoms.device
    n_pairs = torch.repeat_interleave(n_atoms, n_atoms)
    first_atom = torch.repeat_interleave(torch.cumsum(n_atoms, 0) - n_atoms, n_atoms)
    idx_i = torch.repeat_interleave(torch.arange(len(n_pairs), device=device), n_pairs)
    first_pair = torch.cumsum(n_pairs, 0) - n_pairs
    within = torch.arange(len(idx_i), device=device) - first_pair[idx_i]
    return idx_i, first_atom[idx_i] + within


class CSPLayer(nn.Module):
    """One CSPNet message-passing layer."""

    def __init__(self, n_features: int, n_distance: int) -> None:
        """Initialise the layer."""
        super().__init__()
        self.norm = nn.LayerNorm(n_features)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * n_features + 9 + n_distance, n_features),
            nn.SiLU(),
            nn.Linear(n_features, n_features),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * n_features, n_features),
            nn.SiLU(),
            nn.Linear(n_features, n_features),
            nn.SiLU(),
        )

    def forward(
        self,
        h: torch.Tensor,
        gram: torch.Tensor,
        distance: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Return the updated node features."""
        x = self.norm(h)
        messages = self.edge_mlp(torch.cat([x[idx_i], x[idx_j], gram, distance], -1))
        mean = torch.zeros_like(x).index_add_(0, idx_i, messages) / counts
        return h + self.node_mlp(torch.cat([x, mean], dim=-1))


class CSPNet(nn.Module):
    """CSPNet backbone, producing ``n_atom_basis`` invariant features per atom.

    Geometry enters through fractional coordinate differences and the lattice
    Gram matrix ``L L^T``.  Two properties differ from the other backbones:

    * A cell with non-zero volume is required, also for clusters.  Every
      direction is treated as periodic, whatever ``pbc`` says.
    * Messages run between all atoms of a structure, as in DiffCSP.  The cutoff
      only sets how AGeDi builds its neighbour list, which is not used here.

    Because the network sees the lattice, its output is equivariant when atoms
    and lattice are rotated together, not when atoms rotate inside a fixed cell.

    Parameters
    ----------
    n_atom_basis : int
        Size of the node features.
    n_interactions : int
        Number of message-passing layers.
    n_freqs : int
        Number of Fourier frequencies for the fractional differences.
    cutoff : float
        Neighbour-list cutoff in Å, see above.
    max_z : int
        Number of element embeddings, including index 0 for masked atoms.
    conditioning_dim : int
        Total size of the conditionings, such as the diffusion time, that are mixed
        into the atom embeddings.  With 0 the backbone is not conditioned.
    """

    def __init__(
        self,
        n_atom_basis: int = 512,
        n_interactions: int = 6,
        n_freqs: int = 128,
        cutoff: float = 6.0,
        max_z: int = 101,
        conditioning_dim: int = 0,
    ) -> None:
        """Initialise the backbone."""
        super().__init__()
        self.n_atom_basis = n_atom_basis
        self.n_interactions = n_interactions
        self.n_freqs = n_freqs
        self.cutoff = float(cutoff)
        self.max_z = max_z
        self.conditioning_dim = conditioning_dim

        self.cutoff_fn = _Cutoff(cutoff)
        self.embedding = nn.Embedding(max_z, n_atom_basis)
        if conditioning_dim:
            self.conditioning = InputConditioning(n_atom_basis, conditioning_dim)
        self.distance_embedding = FourierEmbedding(n_freqs)
        self.layers = nn.ModuleList(
            [
                CSPLayer(n_atom_basis, self.distance_embedding.dim)
                for _ in range(n_interactions)
            ]
        )
        self.final_norm = nn.LayerNorm(n_atom_basis)

    def get_hparams(self) -> Dict:
        """Return the hyperparameters needed to reconstruct this backbone."""
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            "n_atom_basis": self.n_atom_basis,
            "n_interactions": self.n_interactions,
            "n_freqs": self.n_freqs,
            "cutoff": self.cutoff,
            "max_z": self.max_z,
            "conditioning_dim": self.conditioning_dim,
        }

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute the representation and add it to *batch*."""
        cell, idx_m = batch[CELL], batch[IDX_M]
        # Far below any cell that the diffusion of the cell can visit.
        if (torch.linalg.det(cell).abs() < 1e-12).any():
            raise ValueError(
                "CSPNet works in fractional coordinates and needs a cell with "
                "non-zero volume. Put non-periodic structures in a box, or use "
                "another backbone."
            )

        frac = torch.einsum("ni,nij->nj", batch[R], torch.linalg.inv(cell)[idx_m])
        idx_i, idx_j = all_pairs(batch[N_ATOMS])
        distance = self.distance_embedding(frac[idx_j] - frac[idx_i])
        gram = (cell @ cell.transpose(1, 2)).flatten(1)[idx_m[idx_i]]
        counts = batch[N_ATOMS][idx_m].unsqueeze(-1)

        h = self.embedding(batch[Z])
        if self.conditioning_dim:
            h = self.conditioning(h, batch)
        for layer in self.layers:
            h = layer(h, gram, distance, idx_i, idx_j, counts)
        batch[SCALAR] = self.final_norm(h)
        return batch
