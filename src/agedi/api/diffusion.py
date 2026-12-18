"""Diffusion model creation and loading."""

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import yaml

from agedi.models import ScoreModel
from agedi.utils.loss_balance import LossBalanceSpec

from ._display import _print_loaded_model_info
from ._registry import _build_conditioning, _build_noisers, _build_regressor, _build_score_components


_FC_DEFAULT_CUTOFF = 50.0   # backbone cutoff auto-used when fully_connected=True


def create_diffusion(
    model: str = "PaiNN",
    cutoff: Optional[float] = None,
    feature_size: int = 64,
    n_blocks: int = 4,
    n_rbf: int = 30,
    noisers: Sequence[Union[str, "Noiser"]] = ("CellPositions",),
    sde: Union[str, "SDE", None] = None,
    conditioning: str = "none",
    conditioning_type: str = "scalar",
    time_encoding: str = "simple",
    time_dim: int = 128,
    time_scale: float = 1000.0,
    conditioning_input: Optional[str] = None,
    confinement: Optional[Tuple[float, float]] = None,
    force_field: bool = False,
    reference_energies: Optional[Mapping[Union[int, str], float]] = None,
    force_loss: str = "huber",
    huber_delta: float = 0.01,
    regressor_loss_weight: float = 1.0,
    loss_balance: "LossBalanceSpec" = None,
    loss_balance_momentum: float = 0.99,
    conservative_forces: bool = False,
    lr: float = 1e-4,
    lr_factor: float = 0.95,
    lr_patience: int = 100,
    weight_decay: float = 0.0,
    eps: float = 1e-5,
    guidance_weight: float = -1.0,
    device: Optional[Union[str, torch.device]] = None,
    type_map: Optional[List[int]] = None,
    cell_kwargs: Optional[Dict] = None,
    prediction_type: str = "score",
    sampler: str = "em",
    loss_weighting: str = "uniform",
    fully_connected: bool = False,
    type_corruption: Optional[str] = None,
    type_loss: str = "score_entropy",
    vocabularies: Optional[List[List[int]]] = None,
) -> "Agedi":
    """Create a diffusion model for script-based training and sampling.

    Parameters
    ----------
    model : str, optional
        GNN backbone architecture.  The name is looked up in the model
        registry; use :func:`register_model` to add custom backends.
        The built-in default is ``"PaiNN"`` (SchNetPack PaiNN).
    cutoff : float, optional
        Neighbour-list cutoff radius in Å.  Defaults to ``6.0``.
    feature_size : int, optional
        Embedding / feature dimension.  Defaults to ``64``.
    n_blocks : int, optional
        Number of interaction blocks.  Defaults to ``4``.
    n_rbf : int, optional
        Number of radial basis functions.  Defaults to ``30``.
    noisers : Sequence[str or Noiser], optional
        Noiser identifiers or instances to include.  Defaults to
        ``("CellPositions",)``.  Recognised string identifiers (CamelCase
        preferred; snake_case aliases also accepted for backwards compatibility):

        * ``"Positions"`` / ``"positions"`` – :class:`~agedi.diffusion.noisers.Positions`
          (StandardNormal prior + Normal, for gas-phase clusters).
        * ``"CellPositions"`` / ``"cell_positions"`` – :class:`~agedi.diffusion.noisers.CellPositions`
          (UniformCell prior + Normal, for periodic bulk/surface systems).
        * ``"ConfinedCellPositions"`` / ``"confined_cell_positions"`` –
          :class:`~agedi.diffusion.noisers.ConfinedCellPositions`
          (UniformCellConfined prior + TruncatedNormal, for Z-confined systems).
        * ``"FractionalPositions"`` / ``"fractional_positions"`` –
          :class:`~agedi.diffusion.noisers.FractionalPositions`
          (fractional coordinates on the unit torus).
        * ``"Cell"`` / ``"cell"`` – :class:`~agedi.diffusion.noisers.Cell`,
          combined with ``"FractionalPositions"``.
        * ``"Types"`` / ``"types"`` – :class:`~agedi.diffusion.noisers.Types`.

    sde : str or SDE, optional
        SDE for position noisers.  Short aliases: ``"ve"`` (default),
        ``"vp"``.  Pass an instantiated
        :class:`~agedi.diffusion.sdes.SDE` for full control.
    conditioning : str, optional
        Property to condition on, or ``"none"`` for time-only
        conditioning.  Defaults to ``"none"``.
    conditioning_type : str, optional
        Type of the conditioning module: ``"scalar"`` or ``"integer"``.
        Defaults to ``"scalar"``.
    time_encoding : str, optional
        Encoding of the diffusion time.  ``"simple"`` (default) is one sine and one
        cosine, ``"sinusoidal"`` is
        :class:`~agedi.models.conditionings.SinusoidalTimeConditioning`, which uses
        many frequencies.
    time_dim : int, optional
        Size of the ``"sinusoidal"`` encoding, an even number.  Defaults to ``128``.
    time_scale : float, optional
        Factor on the time in the ``"sinusoidal"`` encoding.  Defaults to ``1000``;
        MatterGen uses ``1``.
    conditioning_input : str, optional
        Where the time and any other conditioning enter the network:
        ``"backbone"``, at the atom embeddings before message passing, or
        ``"heads"``, appended to the finished atom features.  Defaults to
        ``"backbone"`` for GemNet and CSPNet, which have no other option, and to
        ``"heads"`` for the other models.
    confinement : Tuple[float, float], optional
        Z-direction confinement bounds ``(z_min, z_max)`` in Å.
    force_field : bool, optional
        When ``True``, attach a ``diffusion.regressor_model``.  The heads **shares** the
        same representation and translator as the score model so that atomic
        embeddings are learned jointly.  It is trained whenever the training
        batch contains per-atom forces and total energies (i.e. the ASE training structures have
        DFT (or other) energy and forces).  The trained forces head enables force-field guided
        sampling via :class:`~agedi.diffusion.ForcefieldGuidanceConfig`.
        Defaults to ``False``.
    reference_energies : Mapping, optional
        Per-species reference energies keyed by chemical symbol (``"Cu"``) or
        atomic number (``29``), in the energy unit of the training data.  The
        Energy head subtracts them from the regression target (equivalently:
        adds them back to its output), so the network only has to learn the
        residual while predictions stay on the absolute energy scale.
        ``None`` (default) disables the offset.  :func:`train_from_atoms`
        fits these from the training data automatically when *force_field* is
        enabled.  Only used when ``force_field=True``.
    force_loss : str, optional
        Point-wise loss for the forces head: ``"huber"`` (default), ``"mse"``,
        or ``"mae"``.  Only used when ``force_field=True``.
    huber_delta : float, optional
        Transition point of the Huber force loss in eV/Å — below it the loss is
        quadratic, above it linear.  Defaults to ``0.01``.
    regressor_loss_weight : float, optional
        Absolute weight of the force-field (regressor) loss in the total
        training objective:
        ``loss = diffusion_loss + regressor_loss_weight * regressor_loss``.
        Raise it to prioritise energy/force accuracy, lower it to keep the
        force field from dominating the score model.  Defaults to ``1.0``.
        Ignored when ``loss_balance`` is given.  Only used when
        ``force_field=True``.
    loss_balance : float, str, sequence, or None, optional
        Relative split between the two losses — ``"50:50"``, ``"80:20"``,
        ``(0.8, 0.2)``, or a single number giving the regressor fraction.
        Unlike ``regressor_loss_weight``, each term is normalised by a running
        estimate of its own magnitude first, so the split means the same thing
        across systems with different loss scales.  ``None`` (default) keeps
        the absolute weighting.
    loss_balance_momentum : float, optional
        Momentum of the running loss-magnitude averages used by
        ``loss_balance``.  Defaults to ``0.99``.
    conservative_forces : bool, optional
        When ``True``, drop the forces head and instead compute forces as
        ``-dE/dR`` by autograd through the energy head, guaranteeing
        energy/force consistency at the cost of a backward pass on every
        regressor call (this also slows down force-field guided sampling).
        Only used when ``force_field=True``.  Defaults to ``False``.
    lr : float, optional
        Learning rate.  Defaults to ``1e-4``.
    lr_factor : float, optional
        LR-scheduler reduction factor.  Defaults to ``0.95``.
    lr_patience : int, optional
        LR-scheduler patience (epochs).  Defaults to ``100``.
    weight_decay : float, optional
        Optimizer weight-decay.  Defaults to ``0.0``.
    eps : float, optional
        Minimum diffusion time.  Defaults to ``1e-5``.
    guidance_weight : float, optional
        Classifier-free guidance weight.  Defaults to ``-1.0`` (disabled).
    device : str or torch.device, optional
        Target compute device.  When ``None`` CUDA is used if available,
        otherwise CPU.
    type_map : List[int], optional
        Compact type map for the :class:`~agedi.diffusion.noisers.Types`
        noiser.  ``type_map[0]`` must be ``0`` (absorbing state) and
        ``type_map[i]`` is the atomic number for compact index ``i``.
        When provided, the ``Types`` noiser and the ``TypesScore`` head use
        a reduced vocabulary of size ``len(type_map)`` instead of the
        default 100.  Auto-populated by :func:`train_from_atoms` when a
        ``"Types"`` noiser is requested.
    cell_kwargs : dict, optional
        Arguments for a ``"Cell"`` noiser given by name, see
        :class:`~agedi.diffusion.noisers.Cell`.  Filled in by
        :func:`train_from_atoms` from its ``cell_dof`` and the training data.
    type_corruption : str, optional
        How ``"Types"`` corrupts the elements: ``"absorbing"`` (default) masks them,
        ``"uniform"`` replaces them by random ones.
    type_loss : str, optional
        What ``"Types"`` is trained with: ``"score_entropy"`` (default), ``"d3pm"`` for
        the variational bound of D3PM, or ``"one_hot"`` for Gaussian diffusion of
        one-hot vectors, rounded at the end.  The last has no *type_corruption* and
        needs ``conditioning_input="backbone"``.
    vocabularies : List[List[int]], optional
        Separate lists of atomic numbers for ``"Types"``: one for atoms with a fixed
        position and one for all others.  Filled in by :func:`train_from_atoms` for
        ``type_vocabularies="split"``.

    Returns
    -------
    Agedi
        A freshly initialised :class:`~agedi.Agedi` model.
    """
    from agedi import Agedi
    from agedi.diffusion.noisers import OneHotTypes
    from agedi.models.conditionings import (
        FixedPositionConditioning,
        OneHotTypesConditioning,
    )

    torch_device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Build noiser objects first so that the TypesScore head can inherit the
    # correct n_classes from the Types noiser (via the object-based fallback
    # in the PaiNN factory).
    noiser_modules = _build_noisers(noisers, sde=sde, type_map=type_map, prediction_type=prediction_type, sampler=sampler, loss_weighting=loss_weighting, cell_kwargs=cell_kwargs, type_corruption=type_corruption, type_loss=type_loss, vocabularies=vocabularies)

    conditioning_modules = _build_conditioning(
        conditioning,
        type=conditioning_type,
        time_encoding=time_encoding,
        time_dim=time_dim,
        time_scale=time_scale,
    )
    one_hot = [n for n in noiser_modules if isinstance(n, OneHotTypes)]
    conditioning_modules += [OneHotTypesConditioning(n.n_classes) for n in one_hot]
    if any(getattr(n, "vocabularies", None) is not None for n in noiser_modules):
        conditioning_modules.append(FixedPositionConditioning())
    head_dim = feature_size + sum(module.output_dim for module in conditioning_modules)

    # Resolve the cutoff sentinel.
    # - Default (None) with fully_connected=True  → 50 Å so the backbone's RBFs
    #   and CosineCutoff cover the full range of distances seen during sampling.
    # - Default (None) otherwise                  → 6 Å (standard neighbour list).
    # - Explicit value                            → always respected as-is.
    if cutoff is None:
        backbone_cutoff = _FC_DEFAULT_CUTOFF if fully_connected else 6.0
    else:
        backbone_cutoff = cutoff

    translator, representation, heads = _build_score_components(
        model,
        backbone_cutoff,
        noiser_modules,
        feature_size,
        n_blocks,
        head_dim=head_dim,
        n_rbf=n_rbf,
        conditioning_input=conditioning_input,
    )
    if one_hot and not getattr(representation, "conditioning_dim", 0):
        raise ValueError(
            "Diffusion of one-hot vectors needs conditioning_input='backbone', so that "
            "message passing sees them.  Use the same setting for models it is "
            "compared with."
        )

    score_model = ScoreModel(
        translator=translator,
        representation=representation,
        conditionings=conditioning_modules,
        heads=list(heads),
        w=guidance_weight,
    )

    regressor_model = None
    if force_field:
        regressor_model = _build_regressor(
            translator=translator,
            representation=representation,
            feature_size=feature_size,
            reference_energies=reference_energies,
            force_loss=force_loss,
            huber_delta=huber_delta,
            conservative_forces=conservative_forces,
        )

    return Agedi(
        score_model=score_model,
        noisers=noiser_modules,
        regressor_model=regressor_model,
        regressor_loss_weight=regressor_loss_weight,
        loss_balance=loss_balance,
        loss_balance_momentum=loss_balance_momentum,
        optim_config={"lr": lr, "weight_decay": weight_decay},
        scheduler_config={"factor": lr_factor, "patience": lr_patience},
        eps=eps,
        fully_connected=fully_connected,
    ).to(torch_device)


def run_directory(path: Union[str, Path]) -> Path:
    """Return the run directory that *path* belongs to.

    Parameters
    ----------
    path:
        The directory itself, its ``hparams.yaml``, or a file in its
        ``checkpoints`` directory.

    Returns
    -------
    Path
        The directory containing ``hparams.yaml``.
    """
    path = Path(path)
    if path.is_file():
        path = path.absolute()
    if path.suffix in (".yaml", ".yml"):
        return path.parent
    if path.suffix == ".ckpt" or path.is_file():
        return path.parent.parent
    return path


def load_diffusion(
    path: Union[str, Path],
    checkpoint: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> "Agedi":
    """Load a trained diffusion model from an AGeDi log directory.

    The model architecture is fully reconstructed from the Hydra-compatible
    ``diffusion`` config stored in ``hparams.yaml``, so no additional
    parameters are needed.

    Parameters
    ----------
    path:
        Path to the AGeDi log / model directory, its ``hparams.yaml`` file, or
        one of the ``.ckpt`` files in its ``checkpoints`` directory, which is
        then the one that is loaded.
    checkpoint:
        Path to a specific checkpoint file.  Takes precedence over *path*.  When
        neither names one, the latest checkpoint
        (``checkpoints/last_model.ckpt``) is loaded.
    device:
        Device to load the model onto.  When ``None`` CUDA is used if
        available, otherwise CPU.
    """
    from hydra.utils import instantiate as hydra_instantiate

    root_path = run_directory(path)
    if checkpoint is None and Path(path).suffix == ".ckpt":
        checkpoint = path

    params_path = root_path / "hparams.yaml"
    if not params_path.exists():
        raise FileNotFoundError(f"Could not find hparams file: {params_path}")

    with open(params_path, "r") as file:
        params = yaml.safe_load(file)

    if "diffusion" not in params:
        raise ValueError(
            f"hparams.yaml at '{params_path}' does not contain a 'diffusion' key. "
            "Only the current Hydra-based format is supported."
        )

    current_device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    diffusion = hydra_instantiate(params["diffusion"], _convert_="all")
    diffusion = diffusion.to(current_device)

    checkpoint_path = (
        Path(checkpoint)
        if checkpoint is not None
        else root_path / "checkpoints" / "last_model.ckpt"
    )
    checkpoint_data = torch.load(
        checkpoint_path,
        weights_only=True,
        map_location=current_device,
    )
    state_dict = checkpoint_data.get("state_dict", checkpoint_data)
    diffusion.load_state_dict(state_dict)
    diffusion.eval()
    counts = params.get("n_atoms_distribution")
    if counts:
        diffusion.n_atoms_distribution = {int(n): int(c) for n, c in counts.items()}
    _print_loaded_model_info({"diffusion": diffusion.get_hparams()}, checkpoint_path, current_device)
    return diffusion
