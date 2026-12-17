"""Model-backend registry and builder helpers."""

import functools
import inspect
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Model backend registry
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: Dict[str, "Callable"] = {}  # type: ignore[type-arg]


def register_model(name: str, factory: "Callable") -> None:  # type: ignore[type-arg]
    """Register a custom score model backbone factory under *name*.

    The factory is called with the keyword arguments ``cutoff``,
    ``heads``, ``feature_size``, ``n_blocks``, ``head_dim``, and ``n_rbf``
    and must return a 3-tuple ``(translator, representation, List[Head])``.

    A factory may also take ``conditioning_input``, which is then passed if the
    user gives it, see :func:`create_diffusion`.

    Registered models can be selected by passing ``model=name`` to
    :func:`create_diffusion`.

    Parameters
    ----------
    name : str
        Alias used to select this backend (e.g. ``"PaiNN"``).
    factory : Callable
        Factory function with signature::

            factory(cutoff, heads, feature_size, n_blocks, head_dim, n_rbf)
                -> Tuple[Translator, nn.Module, List[Head]]

    Examples
    --------
    ::

        from agedi.functional import register_model

        def my_factory(cutoff, heads, feature_size, n_blocks, head_dim, n_rbf):
            ...
            return translator, representation, head_list

        register_model("MyModel", my_factory)
    """
    _MODEL_REGISTRY[name] = factory


def _resolve_sde(alias: Union[str, "SDE"]) -> "SDE":
    """Resolve an SDE alias string to an :class:`~agedi.diffusion.sdes.SDE` instance.

    Parameters
    ----------
    alias : str or SDE
        A short alias string or an already-instantiated SDE object.
        Recognised aliases are ``"ve"`` and ``"vp"``.

    Returns
    -------
    SDE
        The resolved SDE instance.
    """
    from agedi.diffusion.sdes import SDE, VE, VP

    if isinstance(alias, SDE):
        return alias

    _SDE_ALIASES = {
        "ve": VE,
        "vp": VP,
    }
    if alias not in _SDE_ALIASES:
        raise ValueError(
            f"Unknown SDE alias '{alias}'. "
            f"Valid aliases are: {sorted(_SDE_ALIASES)}"
        )
    return _SDE_ALIASES[alias]()


def _build_type_map_from_data(data: Sequence["Atoms"]) -> List[int]:
    """Build a compact type map from the element types present in training data.

    The map is ``[0, z1, z2, ...]`` where ``z1 < z2 < ...`` are the sorted
    unique atomic numbers found in *data*.  Index 0 is reserved for the
    absorbing state.

    Parameters
    ----------
    data : Sequence[Atoms]
        List of ASE :class:`~ase.Atoms` objects to inspect.

    Returns
    -------
    List[int]
        A list where ``type_map[i]`` is the atomic number corresponding to
        compact index ``i`` (and ``type_map[0] == 0`` for the absorbing state).
    """
    unique_z: set = set()
    for atoms in data:
        unique_z.update(int(z) for z in atoms.get_atomic_numbers())
    return [0] + sorted(unique_z)


def _cell_kwargs_from_data(data: Sequence["Atoms"], dof: str) -> Dict:
    """Arguments of a :class:`~agedi.diffusion.noisers.Cell` noiser for *data*.

    Measures the mean volume per atom or, for ``dof="inplane"``, the mean area
    per atom and the mean length of c.

    Parameters
    ----------
    data : Sequence[Atoms]
        Training structures.
    dof : str
        One of ``"full"``, ``"inplane"`` and ``"frozen"``.

    Returns
    -------
    dict
        Keyword arguments for :class:`~agedi.diffusion.noisers.Cell`.
    """
    import torch

    from agedi.utils.lattice import check_cell_dof, check_inplane_cell

    check_cell_dof(dof)
    if dof == "frozen":
        return {"dof": dof}

    cells = np.stack([np.asarray(atoms.cell) for atoms in data])
    n_atoms = np.array([len(atoms) for atoms in data])
    if (np.abs(np.linalg.det(cells)) < 1e-6).any():
        raise ValueError(f"cell_dof='{dof}' needs a unit cell for every structure.")
    if dof == "full":
        extent = np.abs(np.linalg.det(cells)) / n_atoms
        return {"dof": dof, "extent_per_atom": float(extent.mean())}

    check_inplane_cell(torch.from_numpy(cells))
    area = np.abs(np.linalg.det(cells[:, :2, :2])) / n_atoms
    return {
        "dof": dof,
        "extent_per_atom": float(area.mean()),
        "height": float(np.abs(cells[:, 2, 2]).mean()),
    }


def _build_noisers(
    noisers: Sequence[Union[str, "Noiser"]],
    sde: Union[str, "SDE", None] = None,
    type_map: Optional[List[int]] = None,
    prediction_type: str = "score",
    sampler: str = "em",
    loss_weighting: str = "uniform",
    cell_kwargs: Optional[Dict] = None,
) -> List["Noiser"]:
    """Build a list of Noiser objects from a sequence of noiser names or objects.

    Parameters
    ----------
    noisers : Sequence[Union[str, Noiser]]
        A sequence of noiser identifiers or already-instantiated
        :class:`~agedi.diffusion.noisers.Noiser` objects.  String
        identifiers are resolved via the noiser registry (see
        :meth:`~agedi.diffusion.noisers.Noiser.register`).  Built-in
        identifiers (CamelCase preferred; snake_case aliases also accepted):

        * ``"Positions"`` – :class:`~agedi.diffusion.noisers.Positions`
          (StandardNormal prior + Normal distribution, for clusters).
        * ``"CellPositions"`` – :class:`~agedi.diffusion.noisers.CellPositions`
          (UniformCell prior + Normal distribution, for periodic systems).
        * ``"ConfinedCellPositions"`` –
          :class:`~agedi.diffusion.noisers.ConfinedCellPositions`
          (UniformCellConfined prior + TruncatedNormal distribution, for
          Z-confined surfaces/porous materials).
        * ``"FractionalPositions"`` –
          :class:`~agedi.diffusion.noisers.FractionalPositions`
          (fractional coordinates on the unit torus, for variable cells).
        * ``"Cell"`` – :class:`~agedi.diffusion.noisers.Cell`.
        * ``"Types"`` – :class:`~agedi.diffusion.noisers.Types`.

    sde : str or SDE, optional
        Stochastic differential equation to use for position noisers.  Either a
        short alias (``"ve"``, ``"vp"``) or an already-instantiated
        :class:`~agedi.diffusion.sdes.SDE` object.  Defaults to ``"ve"``.
    type_map : List[int], optional
        Compact type map (see :func:`_build_type_map_from_data`) to pass to
        the :class:`~agedi.diffusion.noisers.Types` noiser when building it
        from a string identifier.  Ignored for all other noiser types and for
        already-instantiated noiser objects.
    cell_kwargs : dict, optional
        Arguments for a :class:`~agedi.diffusion.noisers.Cell` noiser built
        from its name, e.g. from :func:`_cell_kwargs_from_data`.

    Returns
    -------
    List[Noiser]
        Instantiated noisers in the same order as *noisers*.
    """
    from agedi.diffusion.noisers import Noiser, Types

    resolved_sde = _resolve_sde(sde) if sde is not None else None
    noiser_list = []
    for noiser in noisers:
        if isinstance(noiser, Noiser):
            # Apply prediction_type / sampler / loss_weighting to pre-instantiated
            # noisers so that create_diffusion's settings are consistently honoured
            # regardless of whether noisers were passed as strings or objects.
            if hasattr(noiser, "prediction_type") and not noiser.fixed_parameterization:
                if loss_weighting not in ("uniform", "min_snr"):
                    raise ValueError(
                        f"loss_weighting must be 'uniform' or 'min_snr', got {loss_weighting!r}"
                    )
                if prediction_type not in ("score", "epsilon"):
                    raise ValueError(
                        f"prediction_type must be 'score' or 'epsilon', got {prediction_type!r}"
                    )
                if sampler not in ("em", "ddpm"):
                    raise ValueError(
                        f"sampler must be 'em' or 'ddpm', got {sampler!r}"
                    )
                if sampler == "ddpm" and prediction_type != "epsilon":
                    raise ValueError("sampler='ddpm' requires prediction_type='epsilon'")
                noiser.prediction_type = prediction_type
                noiser.sampler = sampler
                noiser.loss_weighting = loss_weighting
            noiser_list.append(noiser)
            continue
        if noiser not in Noiser._registry:
            raise ValueError(
                f"Unknown noiser '{noiser}'. "
                f"Available built-in noisers: {sorted(Noiser._registry)}. "
                "Use Noiser.register() to add a custom noiser."
            )
        if noiser in ("Types", "types") and type_map is not None:
            noiser_list.append(Types(type_map=type_map))
        elif noiser in ("Cell", "cell"):
            noiser_list.append(Noiser._registry[noiser](cell_kwargs=cell_kwargs))
        elif noiser in ("FractionalPositions", "fractional_positions") and sde == "ve":
            # The shared alias means the SDE suited to Cartesian positions;
            # this noiser's own VE default is the one for the unit torus.
            noiser_list.append(Noiser._registry[noiser]())
        else:
            noiser_list.append(Noiser._registry[noiser](sde=resolved_sde, prediction_type=prediction_type, sampler=sampler, loss_weighting=loss_weighting))

    return noiser_list


def _build_conditioning(
    condition: str,
    type: Optional[str] = None,
    time_encoding: str = "simple",
    time_dim: int = 128,
    time_scale: float = 1000.0,
) -> List["Conditioning"]:
    """Build a list of conditioning modules.

    Always includes a :class:`~agedi.models.conditionings.TimeConditioning`.
    When *condition* is not ``"none"``, an additional property-conditioning
    module is appended.

    Parameters
    ----------
    condition : str
        Name of the property to condition on, or ``"none"`` for
        time-only conditioning.
    type : str, optional
        Type of the conditioning module: ``"scalar"`` or ``"integer"``.
        Required when *condition* is not ``"none"``.
    time_encoding : str, optional
        ``"simple"`` for one sine and cosine, or ``"sinusoidal"`` for
        :class:`~agedi.models.conditionings.SinusoidalTimeConditioning`.
    time_dim, time_scale : optional
        Size and time scale of the ``"sinusoidal"`` encoding.

    Returns
    -------
    List[Conditioning]
        The list of conditioning modules.
    """
    from agedi.models.conditionings import SinusoidalTimeConditioning, TimeConditioning

    if time_encoding == "simple":
        conditioning = [TimeConditioning()]
    elif time_encoding == "sinusoidal":
        conditioning = [SinusoidalTimeConditioning(time_dim, scale=time_scale)]
    else:
        raise ValueError(
            f"time_encoding must be 'simple' or 'sinusoidal', got {time_encoding!r}"
        )

    if condition != "none":
        from agedi.models.conditionings import ScalarConditioning, IntegerConditioning

        if type == "scalar":
            conditioning.append(ScalarConditioning(property=condition))
        elif type == "integer":
            conditioning.append(IntegerConditioning(property=condition))
        else:
            raise ValueError(f"Unknown conditioning type '{type}'")

    return conditioning


def _build_score_components(
    model: str,
    cutoff: float,
    heads: Sequence[str],
    feature_size: int,
    n_blocks: int,
    head_dim: int,
    n_rbf: int = 30,
    conditioning_input: Optional[str] = None,
) -> Tuple["Translator", "torch.nn.Module", List["Head"]]:
    """Instantiate the translator, representation, and score heads for a model.

    Parameters
    ----------
    model : str
        Name of the GNN backbone.  The name is looked up in the model
        registry populated via :func:`register_model`.  Use ``"PaiNN"``
        for the built-in SchNetPack PaiNN backend.
    cutoff : float
        Cutoff radius (Å) for the neighbour list.
    heads : Sequence[str]
        Names of score heads to build (``"positions"``, ``"types"``), or the
        noisers to build them for.
    feature_size : int
        Embedding/feature dimension for the backbone.
    n_blocks : int
        Number of interaction blocks in the backbone.
    head_dim : int
        Input dimension for each score head (typically
        ``feature_size + conditioning output dims``).
    n_rbf : int, optional
        Number of radial basis functions.  Default is 30.
    conditioning_input : str, optional
        Where the conditionings enter, ``"heads"`` or ``"backbone"``.  ``None``
        leaves the choice to the model.

    Returns
    -------
    Tuple[Translator, nn.Module, List[Head]]
        A 3-tuple of the translator, the representation backbone, and the list
        of score-head modules.
    """
    if model not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model}'. "
            f"Available built-in models: {sorted(_MODEL_REGISTRY)}. "
            "Use register_model() to add a custom backend."
        )
    factory = _MODEL_REGISTRY[model]
    kwargs = {}
    if conditioning_input is not None:
        if conditioning_input not in ("heads", "backbone"):
            raise ValueError(
                "conditioning_input must be 'heads' or 'backbone', "
                f"got {conditioning_input!r}"
            )
        # Custom factories need not know about this option.
        parameters = inspect.signature(factory).parameters.values()
        if not any(
            p.name == "conditioning_input" or p.kind is p.VAR_KEYWORD for p in parameters
        ):
            raise ValueError(f"Model '{model}' does not support conditioning_input.")
        kwargs["conditioning_input"] = conditioning_input
    return factory(
        cutoff=cutoff,
        heads=heads,
        feature_size=feature_size,
        n_blocks=n_blocks,
        head_dim=head_dim,
        n_rbf=n_rbf,
        **kwargs,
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

    h = []
    for head in heads:
        match head:
            case (
                "Positions"
                | "CellPositions"
                | "ConfinedCellPositions"
                | "positions"
                | "cell_positions"
                | "confined_cell_positions"
            ):
                h.append(
                    PositionsScore(
                        input_dim_scalar=head_dim,
                        input_dim_vector=feature_size,
                    )
                )
            case "Types" | "types":
                h.append(TypesScore(input_dim_scalar=head_dim))
            case _ if hasattr(head, "_key") and head._key in ("pos", "positions"):
                h.append(
                    PositionsScore(
                        input_dim_scalar=head_dim,
                        input_dim_vector=feature_size,
                    )
                )
            case "FractionalPositions" | "fractional_positions":
                h.append(
                    FractionalPositionsScore(
                        input_dim_scalar=head_dim,
                        input_dim_vector=feature_size,
                    )
                )
            case "Cell" | "cell":
                h.append(
                    CellScore(input_dim_scalar=head_dim, cutoff=cutoff, n_rbf=n_rbf)
                )
            case _ if hasattr(head, "_key") and head._key == "frac":
                h.append(
                    FractionalPositionsScore(
                        input_dim_scalar=head_dim,
                        input_dim_vector=feature_size,
                    )
                )
            case _ if hasattr(head, "_key") and head._key == "cell":
                h.append(
                    CellScore(
                        input_dim_scalar=head_dim,
                        dof=getattr(head, "dof", "full"),
                        cutoff=cutoff,
                        n_rbf=n_rbf,
                    )
                )
            case _ if hasattr(head, "_key") and head._key == "x":
                n_classes = getattr(head, "n_classes", 100)
                h.append(TypesScore(input_dim_scalar=head_dim, n_classes=n_classes))
            case _:
                raise ValueError(f"Unknown head '{head}'")

    return translator, representation, h


register_model("PaiNN", _painn_factory)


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
        key = names.get(head) if isinstance(head, str) else getattr(head, "_key", None)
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


register_model("GemNet", _gemnet_factory)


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


register_model("CSPNet", _cspnet_factory)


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


register_model("MACE", _mace_factory)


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


register_model("UMA", uma_factory)
register_model("UMA-frozen", functools.partial(uma_factory, trainable=False))


def _build_regressor(
    translator: "Translator",
    representation: "Representation",
    feature_size: int,
    reference_energies: Optional[Dict[int, float]] = None,
    force_loss: str = "huber",
    huber_delta: float = 0.01,
    conservative_forces: bool = False,
) -> "RegressorModel":
    """Build a :class:`~agedi.models.regressor.RegressorModel` with an Energy head
    and, unless *conservative_forces* is set, a Forces head.

    The force field regressor **shares** the ``translator`` and ``representation``
    from the score model so that the atomic embeddings are learned jointly with
    the diffusion score. By default the
    :class:`~agedi.models.schnetpack.regressor_heads.Forces` and
    :class:`~agedi.models.schnetpack.regressor_heads.Energy` heads are added on
    top of the shared representation. When *conservative_forces* is ``True``,
    only the ``Energy`` head is built and :class:`~agedi.models.regressor.RegressorModel`
    derives the forces as ``-dE/dR`` instead.

    The resulting model is attached to the :class:`~agedi.Agedi` object as
    ``regressor_model`` so that force-field guidance can be used during
    sampling (see :class:`~agedi.diffusion.ForcefieldGuidanceConfig`).

    Parameters
    ----------
    translator : Translator
        The translator from the score model (shared, not copied).
    representation : Representation
        The representation from the score model (shared, not copied).
    feature_size : int
        Embedding/feature dimension of the shared representation.
    reference_energies : Dict[int, float], optional
        Per-species reference energies (keyed by atomic number) that the Energy
        head adds back to its prediction, so the network only learns the
        residual.  ``None`` (default) disables the offset.
    force_loss : str, optional
        Point-wise loss for the forces head: ``"huber"`` (default), ``"mse"``,
        or ``"mae"``.
    huber_delta : float, optional
        Transition point of the Huber force loss in eV/Å.  Defaults to ``0.01``.
    conservative_forces : bool, optional
        When ``True``, skip the ``Forces`` head and compute forces as ``-dE/dR``
        by autograd through the ``Energy`` head instead.  Defaults to ``False``.

    Returns
    -------
    RegressorModel
        An initialised force-regression model (not yet trained).
    """
    from agedi.models.regressor import RegressorModel
    from agedi.models.schnetpack.regressor_heads import Energy, Forces

    if not conservative_forces and type(representation).__name__ == "CSPNet":
        raise ValueError(
            "CSPNet has no vector features to predict forces from. "
            "Use conservative_forces=True."
        )

    # Backbones whose output does not have feature_size channels say so.
    dims = getattr(representation, "feature_dims", [feature_size, feature_size])
    energy_head = Energy(input_dim_scalar=dims[0], reference_energies=reference_energies)
    heads = [energy_head]
    if not conservative_forces:
        heads.append(
            Forces(input_dim_scalar=dims[0], input_dim_vector=dims[1])
        )
    return RegressorModel(
        translator=translator,
        representation=representation,
        heads=heads,
        force_loss=force_loss,
        huber_delta=huber_delta,
        conservative_forces=conservative_forces,
    )
