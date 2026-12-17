from typing import Dict

import torch

from agedi.data import AtomsGraph
from agedi.models.gemnet.gemnet import LATTICE
from agedi.models.graph_translator import GraphTranslator


class GemNetTranslator(GraphTranslator):
    """Translator for :class:`~agedi.models.gemnet.GemNet`.

    The representation holds l=0 and l=1 features.  The l=1 features are sums of
    per-edge features along the edge directions, see
    :class:`~agedi.models.gemnet.GemNet`.

    The tensors for the cell score, present with ``lattice=True``, are kept next
    to the representation, since no other head should read them.
    """

    def add_representation(
        self, batch: AtomsGraph, out: Dict[str, torch.Tensor]
    ) -> AtomsGraph:
        """Store the output of the backbone on *batch*."""
        batch = super().add_representation(batch, out)
        if LATTICE in out:
            batch.add_batch_attr(LATTICE, out[LATTICE], type="node")
        return batch

    def translate_with_representation(
        self, batch: AtomsGraph
    ) -> Dict[str, torch.Tensor]:
        """Translate *batch* together with the stored output of the backbone."""
        translated = super().translate_with_representation(batch)
        if LATTICE in batch:
            translated[LATTICE] = batch[LATTICE]
        return translated
