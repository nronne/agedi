from typing import Dict

import torch

from agedi.data import AtomsGraph, Representation
from agedi.models.graph_translator import GraphTranslator
from agedi.models.mattergen.network import LATTICE

#: Key of the diffusion time in the translated batch.
TIME = "time"


class MatterGenTranslator(GraphTranslator):
    """Translator for :class:`~agedi.models.mattergen.MatterGenGemNet`.

    Also hands the time and the network's lattice output to the heads.  The latter
    belongs to a graph and has no place in a per-atom representation, so it is stored
    on the batch.
    """

    def _translate(self, batch: AtomsGraph) -> Dict[str, torch.Tensor]:
        """Collect the tensors the network and the heads need."""
        translated = super()._translate(batch)
        translated[TIME] = batch.time
        if LATTICE in batch:
            translated[LATTICE] = batch[LATTICE]
        return translated

    def _get_representation(
        self, batch: AtomsGraph, out: Dict[str, torch.Tensor]
    ) -> Representation:
        """Read the representation and keep the lattice output on the batch."""
        batch.add_batch_attr(LATTICE, out[LATTICE], type="graph")
        return super()._get_representation(batch, out)
