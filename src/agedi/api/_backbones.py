"""Factories of the built-in score model backbones.

Each builds the translator, the backbone and one score head per noiser, with the
signature described in :func:`~agedi.functional.register_model`.  They are registered
in :mod:`agedi.api._registry`.  The backbones are imported only when used, since some
need optional dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from types import ModuleType

    import torch

    from agedi.diffusion.noisers import Noiser
    from agedi.models.head import Head
    from agedi.models.translator import Translator


def _require_backbone_input(model: str, conditioning_input: str) -> None:
    """Raise if the conditioning should enter the heads of *model*."""
    if conditioning_input != "backbone":
        raise ValueError(
            f"Model '{model}' takes the conditioning only in the backbone; "
            f"conditioning_input={conditioning_input!r} is not available."
        )


def _generates_cell(heads: Sequence[Union[str, "Noiser"]]) -> bool:
    """Whether *heads* contains a ``Cell`` noiser that is not frozen."""
    return any(
        getattr(head, "_key", head) in ("cell", "Cell")
        and not getattr(head, "is_frozen", False)
        for head in heads
    )


def _build_heads(
    heads: Sequence[Union[str, "Noiser"]],
    model: str,
    positions: Callable[[], "Head"],
    types: Callable[..., "Head"],
    fractional: Optional[Callable[[], "Head"]] = None,
    cell: Optional[Callable[..., "Head"]] = None,
) -> List["Head"]:
    """Build the score head of every noiser in *heads*.

    Parameters
    ----------
    heads : Sequence[str or Noiser]
        Noiser names or instances, as passed to a model factory.
    model : str
        Name of the backbone, for the error message.
    positions, types : Callable
        Build the respective head.  *types* takes ``n_classes``.
    fractional, cell : Callable, optional
        The same for fractional positions and the cell, for backbones that have
        these heads.  *cell* takes ``dof``.

    Returns
    -------
    List[Head]
        One head per entry of *heads*.
    """
    from agedi.models.graph_heads import FrozenCellScore

    names = {
        "Positions": "pos",
        "CellPositions": "pos",
        "ConfinedCellPositions": "pos",
        "positions": "pos",
        "cell_positions": "pos",
        "confined_cell_positions": "pos",
        "FractionalPositions": "frac",
        "fractional_positions": "frac",
        "Cell": "cell",
        "cell": "cell",
        "Types": "x",
        "types": "x",
    }
    built = []
    for head in heads:
        if isinstance(head, str):
            key = names.get(head)
        else:
            key = getattr(head, "_key", None)
            key = "pos" if key == "positions" else key
        if key == "pos":
            built.append(positions())
        elif key == "x":
            built.append(types(n_classes=getattr(head, "n_classes", 100)))
        elif key == "frac" and fractional is not None:
            built.append(fractional())
        elif key == "cell" and cell is not None:
            if getattr(head, "is_frozen", False):
                built.append(FrozenCellScore())
            else:
                built.append(cell(dof=getattr(head, "dof", "full")))
        else:
            raise ValueError(f"Model '{model}' has no score head for '{head}'")
    return built


def _build_equivariant_heads(
    heads: Sequence[Union[str, "Noiser"]],
    model: str,
    representation: "torch.nn.Module",
    module: "ModuleType",
    conditioning_dim: int,
    hidden_dim: int,
    n_rbf: int,
) -> List["Head"]:
    """Build heads that read all degrees of a backbone with ``feature_dims``.

    Parameters
    ----------
    heads : Sequence[str or Noiser]
        Noiser names or instances, as passed to a model factory.
    model : str
        Name of the backbone, for the error message.
    representation : nn.Module
        The backbone.
    module : module
        The subpackage of the backbone, which has a subclass of every head in
        :mod:`agedi.models.equivariant_heads`.
    conditioning_dim : int
        Total size of the conditionings, which are appended to the scalars.
    hidden_dim, n_rbf : int
        Number of channels and of radial basis functions inside the heads.

    Returns
    -------
    List[Head]
        One head per entry of *heads*.
    """
    n_scalars, *others = representation.feature_dims
    kwargs = {
        "input_dims": [n_scalars + conditioning_dim, *others],
        "hidden_dim": hidden_dim,
        "cutoff": representation.cutoff,
        "n_rbf": n_rbf,
        "bound_sums": _generates_cell(heads),
    }
    return _build_heads(
        heads,
        model,
        positions=lambda: module.PositionsScore(**kwargs),
        types=lambda n_classes: module.TypesScore(n_classes=n_classes, **kwargs),
        fractional=lambda: module.FractionalPositionsScore(**kwargs),
        cell=lambda dof: module.CellScore(dof=dof, **kwargs),
    )


def _painn_factory(
    cutoff: float,
    heads: Sequence[str],
    feature_size: int,
    n_blocks: int,
    head_dim: int,
    n_rbf: int,
    conditioning_input: str = "heads",
) -> Tuple["Translator", "torch.nn.Module", List["Head"]]:
    """Factory for the SchNetPack PaiNN score model backend."""
    import schnetpack as spk
    from agedi.models.schnetpack import (
        CellScore,
        ConditionedPaiNN,
        FractionalPositionsScore,
        NormalizedPaiNN,
        PositionsScore,
        TypesScore,
        SchNetPackTranslator,
    )

    translator = SchNetPackTranslator(
        input_modules=[spk.atomistic.PairwiseDistances()]
    )
    # Diffusing the cell visits very dense structures, which need normalised
    # features.  Other models keep the plain network.
    painn = NormalizedPaiNN if _generates_cell(heads) else spk.representation.PaiNN
    kwargs = {}
    if conditioning_input == "backbone":
        if painn is not NormalizedPaiNN:
            painn = ConditionedPaiNN
        kwargs["conditioning_dim"] = head_dim - feature_size
        head_dim = feature_size
    representation = painn(
        n_atom_basis=feature_size,
        n_interactions=n_blocks,
        radial_basis=spk.nn.GaussianRBF(n_rbf=n_rbf, cutoff=cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
        **kwargs,
    )

    vector_dims = {"input_dim_scalar": head_dim, "input_dim_vector": feature_size}
    built = _build_heads(
        heads,
        "PaiNN",
        positions=lambda: PositionsScore(**vector_dims),
        types=lambda n_classes: TypesScore(
            input_dim_scalar=head_dim, n_classes=n_classes
        ),
        fractional=lambda: FractionalPositionsScore(**vector_dims),
        cell=lambda dof: CellScore(
            input_dim_scalar=head_dim, dof=dof, cutoff=cutoff, n_rbf=n_rbf
        ),
    )
    return translator, representation, built


def _gemnet_factory(
    cutoff: float,
    heads: Sequence[str],
    feature_size: int,
    n_blocks: int,
    head_dim: int,
    n_rbf: int,
    conditioning_input: str = "backbone",
) -> Tuple["Translator", "torch.nn.Module", List["Head"]]:
    """Factory for the GemNet-dT score model backend."""
    _require_backbone_input("GemNet", conditioning_input)
    from agedi.models.gemnet import (
        CellScore,
        FractionalPositionsScore,
        GemNet,
        GemNetTranslator,
        PositionsScore,
        TypesScore,
    )

    representation = GemNet(
        n_atom_basis=feature_size,
        n_interactions=n_blocks,
        cutoff=cutoff,
        n_rbf=n_rbf,
        conditioning_dim=head_dim - feature_size,
        lattice=_generates_cell(heads),
    )
    built = _build_heads(
        heads,
        "GemNet",
        positions=lambda: PositionsScore(feature_size),
        types=lambda n_classes: TypesScore(feature_size, n_classes=n_classes),
        fractional=lambda: FractionalPositionsScore(feature_size),
        cell=lambda dof: CellScore(feature_size),
    )
    return GemNetTranslator(), representation, built


def _cspnet_factory(
    cutoff: float,
    heads: Sequence[str],
    feature_size: int,
    n_blocks: int,
    head_dim: int,
    n_rbf: int,
    conditioning_input: str = "backbone",
) -> Tuple["Translator", "torch.nn.Module", List["Head"]]:
    """Factory for the CSPNet score model backend.

    CSPNet has no radial basis; *n_rbf* sets its number of Fourier frequencies.
    """
    _require_backbone_input("CSPNet", conditioning_input)
    from agedi.models.cspnet import (
        CSPNet,
        CSPNetTranslator,
        CellScore,
        FractionalPositionsScore,
        PositionsScore,
        TypesScore,
    )

    representation = CSPNet(
        n_atom_basis=feature_size,
        n_interactions=n_blocks,
        n_freqs=n_rbf,
        cutoff=cutoff,
        conditioning_dim=head_dim - feature_size,
    )
    built = _build_heads(
        heads,
        "CSPNet",
        positions=lambda: PositionsScore(feature_size),
        types=lambda n_classes: TypesScore(feature_size, n_classes=n_classes),
        fractional=lambda: FractionalPositionsScore(feature_size),
        cell=lambda dof: CellScore(feature_size, dof=dof),
    )
    return CSPNetTranslator(), representation, built


def _mace_factory(
    cutoff: float,
    heads: Sequence[str],
    feature_size: int,
    n_blocks: int,
    head_dim: int,
    n_rbf: int,
    conditioning_input: str = "heads",
) -> Tuple["Translator", "torch.nn.Module", List["Head"]]:
    """Factory for the MACE score model backend (randomly initialised)."""
    from agedi.models import mace

    conditioning_dim = head_dim - feature_size
    backbone_dim = conditioning_dim if conditioning_input == "backbone" else 0
    representation = mace.MACE(
        n_atom_basis=feature_size,
        n_interactions=n_blocks,
        cutoff=cutoff,
        n_rbf=n_rbf,
        conditioning_dim=backbone_dim,
    )
    built = _build_equivariant_heads(
        heads,
        "MACE",
        representation,
        mace,
        conditioning_dim=conditioning_dim - backbone_dim,
        hidden_dim=feature_size,
        n_rbf=n_rbf,
    )
    return mace.MACETranslator(), representation, built


def uma_factory(
    cutoff: float,
    heads: Sequence[str],
    feature_size: int,
    n_blocks: int,
    head_dim: int,
    n_rbf: int,
    checkpoint: Optional[str] = None,
    task: str = "omat",
    trainable: bool = True,
    conditioning_input: str = "heads",
) -> Tuple["Translator", "torch.nn.Module", List["Head"]]:
    """Factory for score models on the pretrained UMA trunk.

    The architecture of the trunk is given by its checkpoint: *n_blocks* has no
    effect, *cutoff* must equal that of the checkpoint, and *feature_size* and
    *n_rbf* are the number of channels and radial functions inside the heads.

    To use another task or checkpoint, register a variant::

        from functools import partial
        register_model("UMA-oc20", partial(uma_factory, task="oc20"))

    Parameters
    ----------
    checkpoint : str, optional
        Path or release name of the pretrained trunk.  Defaults to the
        environment variable ``AGEDI_UMA_CHECKPOINT``, or ``"uma-s-1p2p1"``.
    task : str, optional
        UMA task to use the trunk for.
    trainable : bool, optional
        Whether to fine-tune the trunk or keep it frozen.
    """
    import os

    from agedi.models import uma

    if checkpoint is None:
        checkpoint = os.environ.get("AGEDI_UMA_CHECKPOINT", "uma-s-1p2p1")
    conditioning_dim = head_dim - feature_size
    backbone_dim = conditioning_dim if conditioning_input == "backbone" else 0
    representation = uma.UMA.from_checkpoint(
        checkpoint, task=task, trainable=trainable, conditioning_dim=backbone_dim
    )
    if cutoff != representation.cutoff:
        raise ValueError(
            f"The UMA trunk was trained with a cutoff of {representation.cutoff} Å "
            f"and cannot be used with {cutoff} Å."
        )
    type_maps = [getattr(h, "_type_map", None) for h in heads]
    built = _build_equivariant_heads(
        heads,
        "UMA",
        representation,
        uma,
        conditioning_dim=conditioning_dim - backbone_dim,
        hidden_dim=feature_size,
        n_rbf=n_rbf,
    )
    translator = uma.UMATranslator(type_map=next((m for m in type_maps if m), None))
    return translator, representation, built
