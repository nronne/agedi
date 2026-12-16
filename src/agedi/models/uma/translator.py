from typing import Dict, List, Optional

import torch

from agedi.data import AtomsGraph
from agedi.models.graph_translator import GraphTranslator, Z


class UMATranslator(GraphTranslator):
    """Translator for :class:`~agedi.models.uma.UMA`.

    While atom types are diffused with a compact vocabulary, the batch holds
    indices into ``type_map`` instead of atomic numbers.  A backbone trained from
    scratch can use either, but a pretrained one would read index 1 as hydrogen,
    so the indices are mapped back here.

    Outside of diffusion, e.g. in a relaxation, the same backbone receives atomic
    numbers.  Values that are not a valid index are therefore kept.  An atomic
    number smaller than ``len(type_map)`` cannot be told from an index; this
    matters only for vocabularies that combine very light elements with others.

    Parameters
    ----------
    type_map : List[int], optional
        The ``type_map`` of the ``Types`` noiser.  ``None`` if the batch always
        holds atomic numbers.
    """

    def __init__(self, type_map: Optional[List[int]] = None, **kwargs) -> None:
        """Initialise the translator."""
        super().__init__(**kwargs)
        self.type_map = list(type_map) if type_map is not None else None

    def get_hparams(self) -> Dict:
        """Return the hyperparameters needed to reconstruct this translator."""
        return {**super().get_hparams(), "type_map": self.type_map}

    def _translate(self, batch: AtomsGraph) -> Dict[str, torch.Tensor]:
        """Collect the tensors the backbone needs, with true atomic numbers."""
        out = super()._translate(batch)
        if self.type_map is not None:
            x = out[Z]
            table = torch.tensor(self.type_map, device=x.device, dtype=x.dtype)
            is_index = x < len(table)
            out[Z] = torch.where(is_index, table[x.clamp(max=len(table) - 1)], x)
        return out
