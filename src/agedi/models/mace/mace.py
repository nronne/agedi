"""MACE: higher-order equivariant message passing.

Batatia et al., "MACE: Higher Order Equivariant Message Passing Neural Networks
for Fast and Accurate Force Fields", NeurIPS 2022
(https://arxiv.org/abs/2206.07697).  The trunk is assembled from the building
blocks of the ``mace-torch`` package, without its energy read-outs.

The weights are always initialised at random.  Starting from a MACE-MP or
MACE-OFF checkpoint would give this backbone training data that the others do not
have, which would confound a comparison of architectures.

Deviation from the reference implementation: the features of every layer are
passed through :func:`limit_features`.  A layer multiplies up to ``correlation``
neighbourhood features, so its output grows as their cube.  Force-field data
keeps atoms apart, but noised structures contain pairs well below 1 Å, for which
two such layers amplified the features enough to make training diverge.
"""

import os
from typing import Dict, List

import torch
import torch.nn as nn

from agedi.models.graph_translator import (
    IDX_I,
    IDX_J,
    OFFSETS,
    R,
    Z,
    degree_key,
)
from agedi.models.input_conditioning import InputConditioning

_FLAG = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
_flag_before = os.environ.get(_FLAG)
try:
    from agedi.models._e3nn import o3  # isort: skip
    from mace.modules import blocks
except ImportError as error:
    raise ImportError(
        "The MACE backbone needs mace-torch: pip install 'agedi[mace]'"
    ) from error
finally:
    # Importing mace sets this flag, which would turn off the safe loading of
    # checkpoints everywhere else in the process.
    if _flag_before is None:
        os.environ.pop(_FLAG, None)
    else:
        os.environ[_FLAG] = _flag_before


def limit_features(x: torch.Tensor, n_channels: int) -> torch.Tensor:
    """Bound the size of equivariant features, separately for every degree.

    Features of one degree are divided by ``sqrt(1 + mean_c |x_c|^2)``.  This is
    smooth and equivariant, leaves small features nearly unchanged and bounds the
    root mean square over the channels by one.

    Parameters
    ----------
    x : torch.Tensor
        Features ``(n_nodes, n_channels * (lmax + 1) ** 2)``, ordered by degree.
    n_channels : int
        Number of channels of every degree.

    Returns
    -------
    torch.Tensor
        The limited features, with the shape of *x*.
    """
    lmax = round((x.shape[1] // n_channels) ** 0.5) - 1
    parts = x.split([n_channels * (2 * degree + 1) for degree in range(lmax + 1)], 1)
    return torch.cat(
        [p / (1 + p.square().sum(1, keepdim=True) / n_channels).sqrt() for p in parts],
        dim=1,
    )


class MACE(nn.Module):
    """MACE backbone.

    Produces features of the degrees 0 to ``hidden_lmax``.  For each degree they
    are the concatenated features of all layers, ``n_atom_basis * n_interactions``
    channels, because MACE's own read-out also uses every layer.

    MACE has separate weights for every element.  Only those of elements in the
    training data are ever trained, so compare model sizes with
    :meth:`n_active_parameters`, not with the total number of parameters.

    Parameters
    ----------
    n_atom_basis : int
        Number of channels of every degree.
    n_interactions : int
        Number of layers.
    cutoff : float
        Cutoff radius in Å.
    n_rbf : int
        Number of Bessel functions.
    hidden_lmax : int
        Highest degree of the features passed between layers.
    max_ell : int
        Highest degree of the spherical harmonics of the edges.
    correlation : int
        Correlation order; messages have body order ``correlation + 1``.
    avg_num_neighbors : float
        Typical number of neighbours, by which messages are divided.
    max_z : int
        Number of elements, including index 0 for masked atoms.
    conditioning_dim : int
        Total size of the conditionings, such as the diffusion time, that are mixed
        into the atom embeddings.  With 0 the backbone is not conditioned.
    """

    def __init__(
        self,
        n_atom_basis: int = 128,
        n_interactions: int = 2,
        cutoff: float = 6.0,
        n_rbf: int = 8,
        hidden_lmax: int = 2,
        max_ell: int = 3,
        correlation: int = 3,
        avg_num_neighbors: float = 30.0,
        max_z: int = 101,
        conditioning_dim: int = 0,
    ) -> None:
        """Initialise the backbone."""
        super().__init__()
        self.n_atom_basis = n_atom_basis
        self.n_interactions = n_interactions
        self.cutoff = float(cutoff)
        self.n_rbf = n_rbf
        self.hidden_lmax = hidden_lmax
        self.max_ell = max_ell
        self.correlation = correlation
        self.avg_num_neighbors = float(avg_num_neighbors)
        self.max_z = max_z
        self.conditioning_dim = conditioning_dim

        def irreps(lmax: int) -> "o3.Irreps":
            return (
                (o3.Irreps.spherical_harmonics(lmax) * n_atom_basis)
                .sort()[0]
                .simplify()
            )

        elements = o3.Irreps([(max_z, (0, 1))])
        edge_irreps = o3.Irreps.spherical_harmonics(max_ell)

        self.radial_embedding = blocks.RadialEmbeddingBlock(
            r_max=self.cutoff, num_bessel=n_rbf, num_polynomial_cutoff=5
        )
        self.spherical_harmonics = o3.SphericalHarmonics(
            edge_irreps, normalize=True, normalization="component"
        )
        self.node_embedding = blocks.LinearNodeEmbeddingBlock(
            irreps_in=elements, irreps_out=irreps(0)
        )
        if conditioning_dim:
            self.conditioning = InputConditioning(n_atom_basis, conditioning_dim)

        self.interactions = nn.ModuleList()
        self.products = nn.ModuleList()
        features = irreps(0)
        out = irreps(hidden_lmax)
        for _ in range(n_interactions):
            self.interactions.append(
                blocks.RealAgnosticResidualInteractionBlock(
                    node_attrs_irreps=elements,
                    node_feats_irreps=features,
                    edge_attrs_irreps=edge_irreps,
                    edge_feats_irreps=o3.Irreps([(n_rbf, (0, 1))]),
                    target_irreps=irreps(max_ell),
                    hidden_irreps=out,
                    avg_num_neighbors=self.avg_num_neighbors,
                    radial_MLP=[64, 64, 64],
                )
            )
            self.products.append(
                blocks.EquivariantProductBasisBlock(
                    node_feats_irreps=irreps(max_ell),
                    target_irreps=out,
                    correlation=correlation,
                    num_elements=max_z,
                    use_sc=True,
                    # The reduced basis has other weight shapes and is available
                    # only with cuequivariance installed; never using it keeps
                    # checkpoints portable.
                    use_reduced_cg=False,
                )
            )
            features = out

        # resolve_cutoff() reads the neighbour-list cutoff from here.
        self.cutoff_fn = nn.Module()
        self.cutoff_fn.register_buffer("cutoff", torch.tensor([self.cutoff]))

    def get_hparams(self) -> Dict:
        """Return the hyperparameters needed to reconstruct this backbone."""
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            "n_atom_basis": self.n_atom_basis,
            "n_interactions": self.n_interactions,
            "cutoff": self.cutoff,
            "n_rbf": self.n_rbf,
            "hidden_lmax": self.hidden_lmax,
            "max_ell": self.max_ell,
            "correlation": self.correlation,
            "avg_num_neighbors": self.avg_num_neighbors,
            "max_z": self.max_z,
            "conditioning_dim": self.conditioning_dim,
        }

    @property
    def feature_dims(self) -> List[int]:
        """Number of output channels of the degrees 0, 1, ..."""
        return [self.n_atom_basis * self.n_interactions] * (self.hidden_lmax + 1)

    def n_active_parameters(self, n_elements: int) -> int:
        """Count the parameters that are used for data with *n_elements* elements.

        Parameters
        ----------
        n_elements : int
            Number of distinct type indices that occur, counting the masked type
            when atom types are diffused.

        Returns
        -------
        int
            Number of parameters that receive a gradient.
        """
        per_element = [self.node_embedding.linear.weight]
        for interaction, product in zip(self.interactions, self.products):
            per_element.append(interaction.skip_tp.weight)
            per_element.extend(product.symmetric_contractions.parameters())
        n_per_element = sum(p.numel() for p in per_element)
        total = sum(p.numel() for p in self.parameters())
        return total - n_per_element + n_per_element // self.max_z * n_elements

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute the representation and add it to *batch*."""
        pos, idx_i, idx_j = batch[R], batch[IDX_I], batch[IDX_J]
        # MACE passes messages from edge_index[0] to edge_index[1] and points the
        # edge vectors the same way.
        edge_index = torch.stack([idx_j, idx_i])
        edge_vec = pos[idx_i] - pos[idx_j] - batch[OFFSETS]
        # Noised atoms can coincide, where the Bessel functions are 0 / 0.
        length = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True).clamp(min=1e-6)

        elements = nn.functional.one_hot(batch[Z], self.max_z).to(pos.dtype)
        edge_attrs = self.spherical_harmonics(edge_vec)
        edge_feats, cutoff = self.radial_embedding(length, elements, edge_index, None)

        h = self.node_embedding(elements)
        if self.conditioning_dim:
            h = self.conditioning(h, batch)
        layers = []
        for interaction, product in zip(self.interactions, self.products):
            h, skip = interaction(
                node_attrs=elements,
                node_feats=h,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=edge_index,
                cutoff=cutoff,
            )
            h = product(node_feats=h, sc=skip, node_attrs=elements)
            h = limit_features(h, self.n_atom_basis)
            layers.append(h)

        n_components = [2 * degree + 1 for degree in range(self.hidden_lmax + 1)]
        sizes = [self.n_atom_basis * n for n in n_components]
        for degree, parts in enumerate(zip(*(h.split(sizes, dim=1) for h in layers))):
            # e3nn orders the l=1 components as (x, y, z).
            shape = (-1, self.n_atom_basis, n_components[degree])
            features = torch.cat([p.reshape(shape) for p in parts], dim=1)
            batch[degree_key(degree)] = features.transpose(1, 2)
        batch[degree_key(0)] = batch[degree_key(0)].squeeze(1)
        return batch
