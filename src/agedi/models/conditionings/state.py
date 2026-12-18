"""Conditionings on parts of the diffused state that are not in the graph's elements."""

import torch
import torch.nn.functional as F

from .base import Conditioning


class StateConditioning(Conditioning):
    """Base class for input the network always needs.

    Unlike a property that the user asks for, it is never left out, neither in
    training nor for classifier-free guidance.

    Parameters
    ----------
    output_dim : int
        Number of values per atom.
    """

    _property: str

    def __init__(self, output_dim: int, **kwargs) -> None:
        """Initialise the conditioning."""
        for name in ("property", "probability", "input_dim"):
            kwargs.pop(name, None)
        super().__init__(
            property=self._property,
            input_dim=output_dim,
            output_dim=output_dim,
            probability=1.0,
            **kwargs,
        )

    def get_empty_conditioning(self, n: int) -> torch.Tensor:
        """Return zeros of shape ``(n, output_dim)``."""
        return torch.zeros(n, self.output_dim, device=self.device)

    def get_conditioning(self, x: torch.Tensor) -> torch.Tensor:
        """Return the values unchanged."""
        return x

    def _values(self, batch: "AtomsGraph") -> torch.Tensor:
        """Values of every atom, shape ``(n_atoms, output_dim)``."""
        return self.get_conditioning(batch[self.property])

    def forward(self, batch: "AtomsGraph", empty: bool = False) -> "AtomsGraph":
        """Add the values to the representation, whatever *empty* says."""
        self.concatenate(batch, self._values(batch).to(batch.pos.dtype))
        return batch


class OneHotTypesConditioning(StateConditioning):
    """The noised vectors of :class:`~agedi.diffusion.noisers.OneHotTypes`.

    Finished structures have none; they get the one-hot vectors of their elements.

    Parameters
    ----------
    output_dim : int
        ``n_classes`` of the noiser.
    """

    _property = "x_onehot"

    def _values(self, batch: "AtomsGraph") -> torch.Tensor:
        """Values of every atom, shape ``(n_atoms, output_dim)``."""
        if self.property in batch:
            return batch[self.property]
        return F.one_hot(batch.x, num_classes=self.output_dim)


class FixedPositionConditioning(StateConditioning):
    """Whether the position of an atom is fixed, as 0 or 1.

    Tells the network which of the two ``vocabularies`` of
    :class:`~agedi.diffusion.noisers.Types` applies to an atom whose element is masked.
    """

    _property = "mask_pos"

    def __init__(self, output_dim: int = 1, **kwargs) -> None:
        """Initialise the conditioning."""
        super().__init__(output_dim=output_dim, **kwargs)

    def _values(self, batch: "AtomsGraph") -> torch.Tensor:
        """Values of every atom, shape ``(n_atoms, 1)``."""
        return batch.get_mask("pos")[:, None]
