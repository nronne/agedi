from typing import Callable, Dict

import schnetpack.nn as snn
import schnetpack.properties as properties
import torch
import torch.nn as nn
import torch.nn.functional as F

import math

from agedi.models.head import Head
from agedi.utils.lattice import check_cell_dof, free_components, symmetrize_cell


def build_gated_equivariant_mlp(
    s_in: int,
    v_in: int,
    n_out: int,
    n_layers: int = 2,
    activation: Callable = F.silu,
    sactivation: Callable = F.silu,
) -> nn.Sequential:
    """
    Build neural network analog to MLP with `GatedEquivariantBlock`s instead of dense layers.

    Parameters
    ----------
    n_in: int
        Number of input nodes.
    n_out: int
        Number of output nodes.
    n_layers: int
        Number of layers.
    activation: Callable
        Activation function.
    sactivation: Callable
        Activation function for the skip connection.
    n_hidden: int
        Number of hidden nodes.

    Returns
    -------
    nn.Module

    """
    # get list of number of nodes in input, hidden & output layers
    s_neuron = s_in
    v_neuron = v_in
    s_neurons = []
    v_neurons = []
    for i in range(n_layers):
        s_neurons.append(s_neuron)
        v_neurons.append(v_neuron)
        s_neuron = max(n_out, s_neuron // 2)
        v_neuron = max(n_out, v_neuron // 2)
    s_neurons.append(n_out)
    v_neurons.append(n_out)

    n_gating_hidden = s_neurons[:-1]

    # assign a GatedEquivariantBlock (with activation function) to each hidden layer
    layers = [
        snn.GatedEquivariantBlock(
            n_sin=s_neurons[i],
            n_vin=v_neurons[i],
            n_sout=s_neurons[i + 1],
            n_vout=v_neurons[i + 1],
            n_hidden=n_gating_hidden[i],
            activation=activation,
            sactivation=sactivation,
        )
        for i in range(n_layers - 1)
    ]
    # assign a GatedEquivariantBlock (without scalar activation function)
    # to the output layer
    layers.append(
        snn.GatedEquivariantBlock(
            n_sin=s_neurons[-2],
            n_vin=v_neurons[-2],
            n_sout=s_neurons[-1],
            n_vout=v_neurons[-1],
            n_hidden=n_gating_hidden[-1],
            activation=activation,
            sactivation=None,
        )
    )
    # put all layers together to make the network
    out_net = nn.Sequential(*layers)
    return out_net


class PositionsScore(Head):
    """Predict the positions score of the atoms in the structure.

    Parameters
    ----------
    input_dim_scalar: int
        The dimension of the scalar input.
    input_dim_vector: int
        The dimension of the vector input.
    gated_blocks: int
        The number of gated blocks in the network.

    Returns
    -------
    Head

    """

    _key = "pos"

    def __init__(
        self, input_dim_scalar: int = 66, input_dim_vector: int = 64, gated_blocks: int = 3, **kwargs
    ) -> None:
        """Initialize the positions score head.

        Parameters
        ----------
        input_dim_scalar : int, optional
            Dimension of the scalar input features.
        input_dim_vector : int, optional
            Dimension of the vector input features.
        gated_blocks : int, optional
            Number of gated equivariant blocks in the network.
        **kwargs
            Additional keyword arguments forwarded to :class:`~agedi.models.head.Head`.
        """
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.input_dim_vector = input_dim_vector
        self.gated_blocks = gated_blocks
        self.net = build_gated_equivariant_mlp(
            input_dim_scalar,
            input_dim_vector,
            1,
            n_layers=gated_blocks,
        )

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this positions score head."""
        return {
            **super().get_hparams(),
            "input_dim_scalar": self.input_dim_scalar,
            "input_dim_vector": self.input_dim_vector,
            "gated_blocks": self.gated_blocks,
        }

    def _score(self, batch: dict) -> torch.Tensor:
        """Predict the positions score of the atoms in the structure.

        Parameters
        ----------
        batch : dict
            The translated input batch with ``scalar_representation`` and
            ``vector_representation`` keys.

        Returns
        -------
        torch.Tensor
            The predicted positions score.

        """
        scalar_representation = batch["scalar_representation"]
        vector_representation = batch["vector_representation"]

        scalar, vector = self.net([scalar_representation, vector_representation])

        return vector.squeeze(-1)


class TypesScore(Head):
    """Predict the types score of the atoms in the structure.

    Parameters
    ----------
    input_dim_scalar: int
        The dimension of the scalar input.
    input_dim_vector: int
        The dimension of the vector input.

    Returns
    -------
    Head

    """

    _key = "x"

    def __init__(self, input_dim_scalar: int = 66, input_dim_vector: int = 64, n_classes: int = 100, **kwargs) -> None:
        """Initialize the types score head.

        Parameters
        ----------
        input_dim_scalar : int, optional
            Dimension of the scalar input features.
        input_dim_vector : int, optional
            Dimension of the vector input features (unused, kept for API
            consistency).
        n_classes : int, optional
            Number of atom-type classes (output logits).  Must match the
            ``n_classes`` of the corresponding
            :class:`~agedi.diffusion.noisers.Types` noiser.  Defaults to 100.
        **kwargs
            Additional keyword arguments forwarded to :class:`~agedi.models.head.Head`.
        """
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.input_dim_vector = input_dim_vector
        self.n_classes = n_classes
        self.net = nn.Linear(input_dim_scalar, n_classes)
        self.net.weight.data.zero_()
        self.net.bias.data.zero_()

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this types score head."""
        return {
            **super().get_hparams(),
            "input_dim_scalar": self.input_dim_scalar,
            "input_dim_vector": self.input_dim_vector,
            "n_classes": self.n_classes,
        }

    def _score(self, batch: dict) -> torch.Tensor:
        """Predict the types score of the atoms in the structure.

        Parameters
        ----------
        batch : dict
            The translated input batch with a ``scalar_representation`` key.

        Returns
        -------
        torch.Tensor
            The predicted types score.

        """
        scalar_representation = batch["scalar_representation"]

        pred = self.net(scalar_representation)
        return pred



class FractionalPositionsScore(PositionsScore):
    """Predict the noise of the fractional coordinates.

    The Cartesian vectors of :class:`PositionsScore` are converted to
    fractional ones with the cell they were evaluated in.
    """

    _key = "frac"

    def _score(self, batch: dict) -> torch.Tensor:
        """Predict one fractional vector per atom."""
        cartesian = super()._score(batch)
        # inv_ex does not raise for a singular cell; the noiser treats the
        # resulting non-finite values as a zero score.
        inverse = torch.linalg.inv_ex(batch[properties.cell]).inverse
        inverse = inverse[batch[properties.idx_m]]
        return (cartesian.unsqueeze(1) @ inverse).squeeze(1)


class CellScore(Head):
    r"""Predict the noise of the symmetric unit cell.

    The output is a symmetric matrix per structure, the sum of two terms:

    * A mean over the neighbour-list edges of
      :math:`\phi_{ij}\,\hat r_{ij}^T \hat r_{ij}`, with a learned scalar
      :math:`\phi_{ij}`, as in MatterGen.  Directions are measured in the
      frame in which the cell is symmetric.
    * Six numbers from an MLP on the pooled atom features and the symmetric
      cell.  Atom features alone would not do: they cannot tell the lattice
      vectors apart, so a cell and its axis permutation would get the same
      output.

    Both are invariant when the structure is rotated (for ``"inplane"``,
    rotated about z).

    Parameters
    ----------
    input_dim_scalar : int
        Dimension of the scalar input features.
    dof : str
        Free cell components, as for :class:`~agedi.diffusion.noisers.Cell`.
    cutoff : float
        Neighbour-list cutoff in Å, at which edge contributions vanish.
    n_rbf : int
        Number of radial basis functions describing the edge length.
    hidden_dim : int
        Width of the hidden layers.
    """

    _key = "cell"

    def __init__(
        self,
        input_dim_scalar: int = 66,
        dof: str = "full",
        cutoff: float = 6.0,
        n_rbf: int = 30,
        hidden_dim: int = 64,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.input_dim_scalar = input_dim_scalar
        self.dof = check_cell_dof(dof)
        self.cutoff = cutoff
        self.n_rbf = n_rbf
        self.hidden_dim = hidden_dim

        self.radial_basis = snn.GaussianRBF(n_rbf=n_rbf, cutoff=cutoff)
        self.cutoff_fn = snn.CosineCutoff(cutoff)
        self.edge_net = nn.Sequential(
            nn.Linear(2 * input_dim_scalar + n_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Pooled features, the six cell entries and the atom count.
        self.cell_net = nn.Sequential(
            nn.Linear(input_dim_scalar + 7, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 6),
        )
        for net in (self.edge_net, self.cell_net):
            net[-1].weight.data.zero_()
            net[-1].bias.data.zero_()

    def get_hparams(self) -> Dict:
        """Return hyperparameters for this cell score head."""
        return {
            **super().get_hparams(),
            "input_dim_scalar": self.input_dim_scalar,
            "dof": self.dof,
            "cutoff": self.cutoff,
            "n_rbf": self.n_rbf,
            "hidden_dim": self.hidden_dim,
        }

    def _score(self, batch: dict) -> torch.Tensor:
        """Predict a symmetric matrix of shape ``(n_graphs, 3, 3)``."""
        features = batch["scalar_representation"]
        graph = batch[properties.idx_m]
        n_atoms = batch[properties.n_atoms].view(-1, 1).to(features.dtype)
        n_graphs = n_atoms.shape[0]
        symmetric, rotation = symmetrize_cell(batch[properties.cell], self.dof)

        rows, cols = free_components("full")
        length = n_atoms ** (1 / 2 if self.dof == "inplane" else 1 / 3)
        pooled = features.new_zeros(n_graphs, features.shape[1])
        pooled = pooled.index_add(0, graph, features) / n_atoms
        values = self.cell_net(
            torch.cat([pooled, symmetric[:, rows, cols] / length, n_atoms.log()], dim=-1)
        )
        from_cell = values.new_zeros(n_graphs, 3, 3)
        from_cell[:, rows, cols] = values
        from_cell[:, cols, rows] = values

        i, j = batch[properties.idx_i], batch[properties.idx_j]
        vectors = batch[properties.Rij]
        distance = vectors.norm(dim=-1).clamp(min=1e-8)
        edge_graph = graph[i]
        # Atom order within an edge must not matter: sum and absolute
        # difference are symmetric in i and j.
        phi = self.edge_net(
            torch.cat(
                [
                    features[i] + features[j],
                    (features[i] - features[j]).abs(),
                    self.radial_basis(distance),
                ],
                dim=-1,
            )
        ) * self.cutoff_fn(distance).unsqueeze(-1)
        unit = vectors / distance.unsqueeze(-1)
        unit = (unit.unsqueeze(1) @ rotation[edge_graph].transpose(1, 2)).squeeze(1)
        tensor = phi.unsqueeze(-1) * unit.unsqueeze(2) * unit.unsqueeze(1)
        from_edges = tensor.new_zeros(n_graphs, 3, 3).index_add(0, edge_graph, tensor)
        n_edges = torch.bincount(edge_graph, minlength=n_graphs).clamp(min=1)

        return from_cell + from_edges / n_edges.view(-1, 1, 1)
