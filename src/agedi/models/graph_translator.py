"""Backend-neutral translator for backbones implemented directly in PyTorch."""

from typing import Any, Dict

import torch

from agedi.data import AtomsGraph, Representation
from agedi.models.translator import Translator

# Keys of the translated batch.  The values equal those in
# ``schnetpack.properties`` so that the regressor heads, which read schnetpack
# keys, also work on top of these backbones; schnetpack itself is not imported.
Z = "_atomic_numbers"
R = "_positions"
CELL = "_cell"
PBC = "_pbc"
IDX_I = "_idx_i"
IDX_J = "_idx_j"
OFFSETS = "_offsets"
IDX_M = "_idx_m"
N_ATOMS = "_n_atoms"
SCALAR = "scalar_representation"
VECTOR = "vector_representation"
CONDITIONING = "conditioning"


def degree_key(degree: int) -> str:
    """Return the key of the features of *degree*, ``(n, 2 * degree + 1, channels)``.

    Scalars are stored without the component axis, as ``(n, channels)``.
    """
    if degree < 2:
        return (SCALAR, VECTOR)[degree]
    return f"degree_{degree}_representation"


class GraphTranslator(Translator):
    """Translate a batch to a plain dictionary of tensors.

    The backbone receives the dictionary and returns it with
    ``"scalar_representation"`` of shape ``(n_nodes, n_features)`` and,
    optionally, ``"vector_representation"`` of shape
    ``(n_nodes, 3, n_features)`` added.  Higher degrees go under
    :func:`degree_key`, without leaving out a degree in between.

    The vector from atom ``i`` to its neighbour ``j`` along an edge is
    ``R[idx_j] - R[idx_i] + offsets``.
    """

    def get_representation_hparams(self, representation: Any) -> Dict:
        """Return the backbone's own hyperparameters.

        Parameters
        ----------
        representation : any
            The backbone, which must implement ``get_hparams()``.

        Returns
        -------
        dict
            Hyperparameter dictionary with a ``_target_`` key.
        """
        if not hasattr(representation, "get_hparams"):
            raise NotImplementedError(
                f"'{type(representation).__name__}' does not implement get_hparams()"
            )
        return representation.get_hparams()

    def _translate(self, batch: AtomsGraph) -> Dict[str, torch.Tensor]:
        """Collect the tensors the backbone needs.

        Parameters
        ----------
        batch : AtomsGraph
            The input batch of data.

        Returns
        -------
        dict
            The translated batch.
        """
        return {
            N_ATOMS: batch.n_atoms.view(-1),
            Z: batch.x,
            R: batch.pos,
            CELL: batch.cell.reshape(-1, 3, 3),
            PBC: batch.pbc.reshape(-1, 3),
            OFFSETS: batch.shift_vectors,
            IDX_M: batch.batch,
            IDX_I: batch.edge_index[0],
            IDX_J: batch.edge_index[1],
        }

    def _set_positions(
        self, translated: Dict[str, torch.Tensor], pos: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Replace the positions in a translated batch."""
        translated[R] = pos
        return translated

    def _get_representation(
        self, batch: AtomsGraph, out: Dict[str, torch.Tensor]
    ) -> Representation:
        """Read the representation from the output of the backbone."""
        features = {0: out[SCALAR].unsqueeze(2)}
        while (key := degree_key(len(features))) in out:
            features[len(features)] = out[key].transpose(1, 2)
        return Representation(irreps=features)

    def _translate_representation(
        self, rep: Representation, translated_batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Add a (conditioned) representation to a translated batch."""
        translated_batch[SCALAR] = rep.scalar.squeeze(2)
        for degree in rep.degrees[1:]:
            translated_batch[degree_key(degree)] = rep[degree].transpose(1, 2)
        return translated_batch

    def add_conditioning(
        self, translated_batch: Dict[str, torch.Tensor], conditioning: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Add a conditioning ``(n_nodes, dim)`` for the backbone to read."""
        translated_batch[CONDITIONING] = conditioning
        return translated_batch
