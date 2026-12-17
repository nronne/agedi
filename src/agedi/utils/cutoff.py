"""Neighbour-list cutoff of a trained model."""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from agedi import Agedi


def resolve_cutoff(diffusion: "Agedi", cutoff: Optional[float] = None) -> float:
    """Return the neighbour-list cutoff to build graphs with.

    Parameters
    ----------
    diffusion:
        A trained :class:`~agedi.Agedi` model.
    cutoff:
        Explicit cutoff in Å.  When ``None`` (default), it is read from the
        model's representation, falling back to ``6.0`` when the
        representation does not expose one.

    Returns
    -------
    float
        The cutoff radius in Å.
    """
    if cutoff is not None:
        return float(cutoff)

    try:
        cf = diffusion.score_model.representation.cutoff_fn
        if hasattr(cf, "cutoff") and cf.cutoff.numel() > 0:
            return float(cf.cutoff[0])
    except AttributeError:
        pass
    return 6.0


def resolve_sampling_cutoff(
    diffusion: "Agedi", cutoff: Optional[float] = None
) -> float:
    """Return the neighbour-list cutoff for sampling.

    The same as :func:`resolve_cutoff`, except for fully connected models.  These
    connect all atoms whatever the cutoff, and the long range of their radial basis
    must not be used to build neighbour lists of periodic templates.

    Parameters
    ----------
    diffusion:
        A trained :class:`~agedi.Agedi` model.
    cutoff:
        Explicit cutoff in Å, or ``None`` for that of the model.

    Returns
    -------
    float
        The cutoff radius in Å.
    """
    if cutoff is None and getattr(diffusion, "fully_connected", False):
        return 6.0
    return resolve_cutoff(diffusion, cutoff)
