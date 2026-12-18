"""Training orchestration."""

import logging
import math
import warnings

import torch
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ase import Atoms
from lightning import Trainer
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger

from agedi.data import Dataset
from agedi.utils.loss_balance import LossBalanceSpec
from agedi.data.callbacks import (
    EMACallback,
    EpochProgressPrinter,
    GradNormLogger,
    HParamsMetricLogger,
    TrainingPhase,
)

from ._display import _extract_data_info, _print_log_path, _print_training_config
from .dataset import create_dataset
from .diffusion import create_diffusion, load_diffusion


# ---------------------------------------------------------------------------
# Config key sets for train_from_config
# ---------------------------------------------------------------------------

#: Parameters forwarded to :func:`train_from_atoms` from the config dict.
_TRAIN_FROM_ATOMS_KEYS = frozenset(
    [
        "model",
        "cutoff",
        "feature_size",
        "n_blocks",
        "n_rbf",
        "noisers",
        "sde",
        "conditioning",
        "conditioning_type",
        "time_encoding",
        "time_dim",
        "time_scale",
        "conditioning_input",
        "mask",
        "confinement",
        "force_field",
        "reference_energies",
        "force_loss",
        "huber_delta",
        "regressor_loss_weight",
        "loss_balance",
        "loss_balance_momentum",
        "conservative_forces",
        "batch_size",
        "train_split",
        "val_split",
        "repeat",
        "canonical_cell",
        "cell_dof",
        "lr",
        "lr_factor",
        "lr_patience",
        "weight_decay",
        "eps",
        "guidance_weight",
        "n_classes",
        "checkpoint",
        "prediction_type",
        "sampler",
        "loss_weighting",
        "fully_connected",
        "type_corruption",
        "type_loss",
        "type_vocabularies",
    ]
)

#: Parameters forwarded to :func:`create_trainer` (as ``**trainer_kwargs``).
_TRAINER_KEYS = frozenset(
    [
        "epochs",
        "max_time",
        "logger",
        "log_dir",
        "project",
        "name",
        "ema_decay",
        "log_interval",
        "gradient_clip_val",
        "progress_bar",
        "repeat_epoch",
    ]
)


def _resolve_reference_energies(
    reference_energies: Union[str, Mapping[Union[int, str], float], None],
    *,
    data: Sequence[Atoms],
    regressor_data: Optional[Sequence[Atoms]] = None,
    force_field: bool = False,
) -> Optional[Dict[int, float]]:
    """Resolve the ``reference_energies`` argument of :func:`train_from_atoms`.

    Parameters
    ----------
    reference_energies:
        ``"auto"`` (fit from the data), an explicit mapping keyed by chemical
        symbol or atomic number, or ``None`` (disabled).
    data:
        Training structures used for the fit.
    regressor_data:
        Optional regressor-only structures; also included in the fit.
    force_field:
        When ``False`` no regressor is built and ``None`` is returned.

    Returns
    -------
    Dict[int, float] or None
        Reference energies keyed by atomic number, or ``None`` when disabled.

    Raises
    ------
    ValueError
        If *reference_energies* is a string other than ``"auto"``, or if an
        explicit mapping contains unknown species or non-numeric values.
    """
    from agedi.utils.reference_energies import (
        fit_reference_energies,
        format_reference_energies,
        normalize_reference_energies,
    )

    if not force_field or reference_energies is None:
        return None

    if isinstance(reference_energies, str):
        if reference_energies.lower() != "auto":
            raise ValueError(
                f"reference_energies='{reference_energies}' is not recognized; "
                'use "auto", a mapping from species to energy, or None.'
            )
        structures = list(data) + list(regressor_data or [])
        fitted = fit_reference_energies(structures)
        if fitted:
            logging.getLogger(__name__).info(
                "Fitted per-species reference energies: %s",
                format_reference_energies(fitted),
            )
        return fitted or None

    return normalize_reference_energies(reference_energies) or None


def _forcefield_hparams(diffusion: "Agedi") -> Dict:
    """Summarise the force-field settings of *diffusion* for ``hparams.yaml``.

    Parameters
    ----------
    diffusion:
        The (possibly checkpoint-loaded) model.

    Returns
    -------
    dict
        Display metadata: ``force_field`` and, when a regressor is attached,
        ``reference_energies`` (keyed by chemical symbol), ``force_loss``,
        ``huber_delta``, whichever of ``loss_balance`` /
        ``regressor_loss_weight`` is in effect, and ``conservative_forces``.
    """
    from ase.data import chemical_symbols

    regressor = getattr(diffusion, "regressor_model", None)
    if regressor is None:
        return {"force_field": False}

    balance = getattr(diffusion, "loss_balance", None)
    info: Dict = {"force_field": True}
    if balance is None:
        info["regressor_loss_weight"] = float(
            getattr(diffusion, "regressor_loss_weight", 1.0)
        )
    else:
        info["loss_balance"] = list(balance)
    for head in getattr(regressor, "heads", []):
        if getattr(head, "key", None) == "energy" and hasattr(head, "reference_energy_dict"):
            references = head.reference_energy_dict
            info["reference_energies"] = {
                chemical_symbols[z]: value for z, value in sorted(references.items())
            } or None
    if hasattr(regressor, "get_config"):
        config = regressor.get_config()
        info["force_loss"] = config["force_loss"]
        info["huber_delta"] = config["huber_delta"]
        info["conservative_forces"] = config.get("conservative_forces", False)
    return info


def create_trainer(
    *,
    epochs: int = -1,
    max_time: Optional[Union[int, Dict, timedelta]] = 24,
    accelerator: str = "auto",
    devices: int = 1,
    logger: str = "tensorboard",
    log_dir: str = "logs",
    project: str = "agedi",
    name: str = "agedi",
    log_interval: int = 10,
    gradient_clip_val: float = 10.0,
    progress_bar: bool = False,
    print_epoch_interval: int = 10,
    log_grad_norm: bool = True,
    repeat: Optional[int] = None,
    repeat_epoch: Optional[int] = None,
    hparams: Optional[Dict] = None,
    extra_callbacks: Optional[List[Callback]] = None,
    ema_decay: Optional[float] = None,
) -> Trainer:
    """Create a Lightning trainer configured for AGeDi.

    Parameters
    ----------
    epochs:
        Maximum number of training epochs (``-1`` = unlimited).
    max_time:
        Wall-clock time limit for training.  Accepts:

        * ``int``   – number of *hours* (e.g. ``24`` ≡ 24 hours).
        * ``dict``  – Lightning-style mapping, e.g.
          ``{"days": 0, "hours": 12, "minutes": 30, "seconds": 0}``.
        * :class:`datetime.timedelta` – a Python timedelta object.
        * ``None``  – no time limit.
    accelerator:
        Hardware accelerator to use (e.g. ``"auto"``, ``"gpu"``, ``"cpu"``).
        Default: ``"auto"``.
    devices:
        Number of devices to train on.  Default: ``1``.
    logger:
        Logging backend: ``"tensorboard"`` (default) or ``"wandb"``.
    log_dir:
        Root directory for logs and checkpoints.  Default: ``"logs"``.
    project:
        WandB project name (only used when ``logger="wandb"``).
    name:
        Experiment display name used by TensorBoard and WandB as the
        run sub-directory / run name.  Default: ``"agedi"``.
    log_interval:
        How often (in steps) to log metrics.  Default: ``10``.
    gradient_clip_val:
        Maximum gradient norm for gradient clipping.  Default: ``10.0``.
    progress_bar:
        Whether to show a Lightning progress bar.  Default: ``False``.
    print_epoch_interval:
        Print a one-line training summary to stdout every this many epochs.
        Set to ``0`` to disable.  Default: ``10``.
    log_grad_norm:
        Whether to log the total gradient norm during training.
        Disable for large models where the per-step overhead is undesirable.
        Default: ``True``.
    repeat:
        Number of repetition levels for cell-repeat data augmentation.
        Must be set together with *repeat_epoch*.  When ``None`` (default),
        no repetition augmentation is applied.
    repeat_epoch:
        How many epochs between repetition-level increases.  Required when
        *repeat* is set.
    hparams:
        Hyperparameters dict logged to ``hparams.yaml`` via
        :class:`~agedi.data.callbacks.HParamsMetricLogger`.  When ``None``
        (default), no extra hyperparameter logging is performed.
    extra_callbacks:
        Extra Lightning callbacks to append to the default callback list.
        When ``None`` (default) only the built-in callbacks are used.
    ema_decay:
        When set, install an :class:`~agedi.data.callbacks.EMACallback`
        with this decay rate. It maintains an exponential moving average of
        every trainable parameter and copies it into the live model when
        training stops, so sampling, checkpointing, and (deliberately) the
        next call to ``fit()`` on this trainer all see the smoothed weights
        rather than the last noisy gradient step. Particularly relevant for
        GO-Diff-style loops that retrain the same trainer repeatedly on a
        small, shifting replay buffer. ``None`` (default) disables it,
        matching prior behaviour exactly.

    Returns
    -------
    lightning.Trainer
        A configured :class:`~lightning.Trainer` ready to call
        ``trainer.fit(diffusion, dataset)``.
    """
    if max_time is None:
        _max_time = None
    elif isinstance(max_time, int):
        _max_time = {"hours": max_time}
    elif isinstance(max_time, (dict, timedelta)):
        _max_time = max_time
    else:
        raise TypeError(
            f"max_time must be None, int (hours), dict, or timedelta; "
            f"got {type(max_time).__name__}"
        )
    if logger == "tensorboard":
        run_logger = TensorBoardLogger(save_dir=log_dir, name=name)
    elif logger == "wandb":
        run_logger = WandbLogger(
            save_dir=log_dir,
            project=project,
            name=name,
        )
    else:
        raise ValueError(
            f'Unknown logger "{logger}". Valid options are: tensorboard, wandb'
        )

    callbacks = [
        LearningRateMonitor(logging_interval="epoch"),
        ModelCheckpoint(
            filename="best_model",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
        ),
        ModelCheckpoint(
            filename="last_model",
            monitor=None,
            save_top_k=1,
            every_n_epochs=1,
        ),
    ]

    if log_grad_norm:
        callbacks.append(GradNormLogger(log_every_n_steps=log_interval))

    if print_epoch_interval > 0:
        callbacks.append(EpochProgressPrinter(print_epoch_interval))

    if repeat is not None:
        if repeat_epoch is None:
            raise ValueError("repeat_epoch must be set when repeat is not None")
        callbacks.append(TrainingPhase(repeat, [repeat_epoch for _ in range(repeat - 1)]))

    if hparams is not None:
        callbacks.append(HParamsMetricLogger(hparams))

    if ema_decay is not None:
        callbacks.append(EMACallback(decay=ema_decay))

    if extra_callbacks is not None:
        callbacks.extend(extra_callbacks)

    return Trainer(
        accelerator=accelerator,
        devices=devices,
        max_epochs=epochs,
        max_time=_max_time,
        logger=run_logger,
        callbacks=callbacks,
        gradient_clip_val=gradient_clip_val,
        enable_progress_bar=progress_bar,
        enable_model_summary=False,
        log_every_n_steps=log_interval,
        reload_dataloaders_every_n_epochs=1 if repeat is not None else 0,
        inference_mode=False,
    )


def train(
    diffusion: "Agedi",
    dataset: Dataset,
    trainer: Optional[Trainer] = None,
    ckpt_path: Optional[Union[str, Path]] = None,
    **trainer_kwargs,
) -> Trainer:
    """Train a diffusion model and return the trainer used.

    Parameters
    ----------
    diffusion:
        The diffusion model to train.
    dataset:
        The dataset to train on.
    trainer:
        A pre-configured Lightning :class:`~lightning.Trainer`.  When
        ``None`` a new trainer is created from *trainer_kwargs*.
    ckpt_path:
        Path to a Lightning checkpoint (``.ckpt``) to resume training from.
        When provided the full training state (model weights, optimiser,
        LR-scheduler, and epoch counter) is restored before fitting.
        Equivalent to passing ``ckpt_path`` to ``trainer.fit()``.
    **trainer_kwargs:
        Additional keyword arguments forwarded to :func:`create_trainer`
        when *trainer* is ``None``.
    """
    if getattr(diffusion, "fully_connected", False) and not dataset.fully_connected:
        dataset.fully_connected = True
        if dataset.dataset is not None:
            fc = torch.tensor([1])
            for g in dataset.dataset:
                g["fully_connected"] = fc

    # Suppress Lightning's verbose INFO output; our Rich panels provide that context.
    _lightning_logger = logging.getLogger("lightning.pytorch")
    _prev_level = _lightning_logger.level
    _lightning_logger.setLevel(logging.WARNING)
    try:
        current_trainer = trainer or create_trainer(**trainer_kwargs)
        _print_log_path(current_trainer)
        if ckpt_path is not None:
            current_trainer.fit(diffusion, dataset, ckpt_path=str(ckpt_path))
        else:
            current_trainer.fit(diffusion, dataset)
    finally:
        _lightning_logger.setLevel(_prev_level)
    return current_trainer


def train_from_atoms(
    data: Sequence[Atoms],
    *,
    model: str = "PaiNN",
    cutoff: Optional[float] = None,
    feature_size: int = 64,
    n_blocks: int = 4,
    n_rbf: int = 30,
    noisers: Sequence[str] = ("CellPositions",),
    sde: Union[str, "SDE", None] = None,
    conditioning: str = "none",
    conditioning_type: str = "scalar",
    time_encoding: str = "simple",
    time_dim: int = 128,
    time_scale: float = 1000.0,
    conditioning_input: Optional[str] = None,
    mask: str = "none",
    confinement: Optional[Tuple[float, float]] = None,
    force_field: bool = False,
    reference_energies: Union[str, Mapping[Union[int, str], float], None] = "auto",
    force_loss: str = "huber",
    huber_delta: float = 0.01,
    regressor_loss_weight: float = 1.0,
    loss_balance: "LossBalanceSpec" = None,
    loss_balance_momentum: float = 0.99,
    conservative_forces: bool = False,
    batch_size: int = 64,
    train_split: Union[float, int] = 0.9,
    val_split: Union[float, int] = 0.1,
    repeat: Optional[int] = None,
    canonical_cell: bool = False,
    cell_dof: str = "full",
    lr: float = 1e-4,
    lr_factor: float = 0.95,
    lr_patience: int = 100,
    weight_decay: float = 0.0,
    eps: float = 1e-5,
    guidance_weight: float = -1.0,
    data_path: Optional[str] = None,
    regressor_data: Optional[Sequence[Atoms]] = None,
    checkpoint: Optional[Union[str, Path]] = None,
    trainer: Optional[Trainer] = None,
    n_classes: Optional[int] = None,
    prediction_type: str = "score",
    sampler: str = "em",
    loss_weighting: str = "uniform",
    fully_connected: bool = False,
    type_corruption: Optional[str] = None,
    type_loss: str = "score_entropy",
    type_vocabularies: str = "shared",
    **trainer_kwargs,
) -> Tuple["Agedi", Dataset, Trainer]:
    """Build (or restore), train, and return an AGeDi model from ASE Atoms data.

    When a ``"Types"`` noiser is included and no *checkpoint* is given, the
    unique element types present in *data* are automatically detected and a
    compact type map is built so that the vocabulary size equals the number of
    distinct element types (plus the absorbing state at index 0).  The
    ``n_classes`` parameter can be used to restrict the vocabulary to the
    *n_classes* most frequently occurring element types (sorted by atomic
    number).

    Parameters
    ----------
    data:
        ASE :class:`~ase.Atoms` objects to train on.
    model:
        GNN backbone architecture name.  Looked up in the model registry;
        use :func:`register_model` to add custom backends.  Default:
        ``"PaiNN"`` (SchNetPack PaiNN).
    cutoff:
        Neighbour-list cutoff radius in Å.  Default: ``6.0``.
    feature_size:
        Embedding / feature dimension.  Default: ``64``.
    n_blocks:
        Number of interaction blocks in the GNN backbone.  Default: ``4``.
    n_rbf:
        Number of radial basis functions.  Default: ``30``.
    noisers:
        Sequence of noiser identifiers.  Recognised string identifiers:
        ``"Positions"``, ``"CellPositions"``, ``"ConfinedCellPositions"``,
        ``"Types"`` (snake_case aliases also accepted).
        Default: ``("CellPositions",)``.
    sde:
        SDE for position noisers.  Short aliases: ``"ve"`` (default),
        ``"vp"``.  Pass an instantiated
        :class:`~agedi.diffusion.sdes.SDE` for full control.
    conditioning:
        Per-structure property to condition on (read from
        ``atoms.info[conditioning]`` or ``atoms.get_<conditioning>()``),
        or ``"none"`` for time-only conditioning (default).
    conditioning_type:
        Type of the conditioning module: ``"scalar"`` (default) or
        ``"integer"``.
    time_encoding:
        Encoding of the diffusion time.  ``"simple"`` (default) is one sine and one
        cosine, ``"sinusoidal"`` is
        :class:`~agedi.models.conditionings.SinusoidalTimeConditioning`, which uses
        many frequencies.
    time_dim:
        Size of the ``"sinusoidal"`` encoding, an even number.  Defaults to ``128``.
    time_scale:
        Factor on the time in the ``"sinusoidal"`` encoding.  Defaults to ``1000``;
        MatterGen uses ``1``.
    conditioning_input:
        Where the time and any other conditioning enter the network:
        ``"backbone"``, at the atom embeddings before message passing, or
        ``"heads"``, appended to the finished atom features.  Defaults to
        ``"backbone"`` for GemNet and CSPNet, which have no other option, and to
        ``"heads"`` for the other models.
    mask:
        Atom-masking strategy for atoms tagged with ASE
        :class:`~ase.constraints.FixAtoms`: ``"MaskFixed"`` (freeze positions
        and elements), ``"MaskFixedPositions"`` (freeze positions, diffuse
        elements), ``"MaskFixedTypes"`` (freeze elements, diffuse positions)
        or ``"none"`` (default).
    confinement:
        Z-direction confinement bounds ``(z_min, z_max)`` in Å.  Required
        when using the ``"ConfinedCellPositions"`` noiser.
    force_field:
        When ``True``, attach a regressor head (sharing the backbone) that
        predicts per-atom forces and total energy.  Enables force-field
        guided sampling via :class:`~agedi.diffusion.ForcefieldGuidanceConfig`.
        The training data must contain DFT (or other) forces and energy.
        Default: ``False``.
    reference_energies:
        Per-species reference energies subtracted from the energy target when
        ``force_field=True``.  Accepts:

        * ``"auto"`` (default) – fit ``E_total ≈ Σ_Z n_Z E⁰_Z`` by linear
          least squares over the training structures (including
          *regressor_data*) that carry an energy.
        * a mapping keyed by chemical symbol or atomic number, e.g.
          ``{"Cu": -3.72, "O": -4.95}`` – use these values directly.
        * ``None`` – no reference subtraction.

        The offset is applied inside the energy head, so predicted energies
        remain on the absolute scale of the training data.  Ignored when
        *force_field* is ``False`` or when a *checkpoint* is given (the values
        are then restored from the checkpoint).
    force_loss:
        Point-wise loss for the forces head: ``"huber"`` (default), ``"mse"``,
        or ``"mae"``.  The Huber loss is quadratic below *huber_delta* and
        linear above, which keeps a few large force labels from dominating the
        gradient.
    huber_delta:
        Transition point of the Huber force loss in eV/Å.  Default: ``0.01``.
    regressor_loss_weight:
        *Absolute* weight of the force-field loss:
        ``loss = diffusion_loss + regressor_loss_weight * regressor_loss``.
        Raise it to prioritise energy/force accuracy, lower it to keep the
        force field from dominating the score model.  Both terms are logged
        separately (``train/regressor_loss`` and the per-noiser losses), so the
        balance can be checked during training.  Ignored when *loss_balance*
        is given, when *force_field* is ``False``, or when a *checkpoint* is
        given (the value is then restored from the checkpoint).
        Default: ``1.0``.
    loss_balance:
        *Relative* split between the diffusion and force-field losses, as an
        alternative to *regressor_loss_weight*.  Accepts ``"50:50"``,
        ``"80:20"``, ``(0.8, 0.2)``, or a single number giving the regressor
        fraction.  Each term is divided by a running estimate of its own
        magnitude before the fractions are applied, so the same split transfers
        between systems whose raw loss scales differ — which an absolute weight
        does not.  The achieved fractions are logged as
        ``train/diffusion_fraction`` and ``train/regressor_fraction``.
        ``None`` (default) keeps the absolute weighting.
    loss_balance_momentum:
        Momentum of the running loss-magnitude averages used by
        *loss_balance*.  Default: ``0.99``.
    conservative_forces:
        When ``True``, drop the forces head and compute forces as ``-dE/dR``
        by autograd through the energy head, guaranteeing energy/force
        consistency at the cost of a backward pass on every regressor call.
        Only used when ``force_field=True``.  Default: ``False``.
    batch_size:
        Mini-batch size used during training.  Default: ``64``.
    train_split:
        Fraction or absolute count of structures for the training split.
        Default: ``0.9``.
    val_split:
        Fraction or absolute count of structures for the validation split.
        Default: ``0.1``.
    repeat:
        When given, augment the dataset by repeating each structure up to
        ``repeat`` times along the first two cell vectors.  Requires
        ``repeat_epoch`` (passed via ``**trainer_kwargs``) to specify how
        often the repetition level increases.
    canonical_cell:
        Store unit cells in canonical lower-triangular form.  Default:
        ``False``.
    cell_dof:
        Which part of the cell a ``"Cell"`` noiser generates: ``"full"``
        (default), ``"inplane"`` for 2D materials, or ``"frozen"``.  The
        noiser's prior is fitted to the cells in *data*.
    lr:
        Learning rate.  Default: ``1e-4``.
    lr_factor:
        LR-scheduler reduction factor.  Default: ``0.95``.
    lr_patience:
        LR-scheduler patience (epochs).  Default: ``100``.
    weight_decay:
        Optimiser weight decay.  Default: ``0.0``.
    eps:
        Minimum diffusion time value.  Default: ``1e-5``.
    guidance_weight:
        Classifier-free guidance weight.  Default: ``-1.0`` (disabled).
    data_path:
        String path to the training data file; stored in ``hparams.yaml``
        for reference only.  When ``None``, no path metadata is saved.
    regressor_data:
        Optional additional ASE Atoms objects used *exclusively* for
        training the force-field regressor head.  Structures here are never
        passed through the diffusion loss.  Each structure must have an ASE
        calculator with energy and forces attached.
    checkpoint:
        Path to a previously saved run directory (containing ``hparams.yaml``)
        or directly to a ``.ckpt`` checkpoint file.  When provided the model
        architecture and weights are loaded from the checkpoint instead of
        being built from the architecture parameters (*model*, *cutoff*,
        *feature_size*, etc.).  The full training state (optimiser,
        LR-scheduler, epoch counter) is also restored so that training
        continues seamlessly.  Supply *data* to train on new data, or use
        the original data path to resume on the same dataset.
    trainer:
        A pre-configured Lightning :class:`~lightning.Trainer`.  When
        ``None`` (default) a new trainer is built from ``**trainer_kwargs``.
    n_classes:
        Number of element-type classes to use for the
        :class:`~agedi.diffusion.noisers.Types` noiser (not counting the
        absorbing state at index 0).  When ``None`` (default), all distinct
        element types present in *data* are used.  Must not exceed the number
        of distinct types in the training data.  Ignored when *checkpoint* is
        provided (the vocabulary is loaded from the checkpoint).
    type_corruption:
        How the ``"Types"`` noiser corrupts the elements: ``"absorbing"`` (default)
        masks them, ``"uniform"`` replaces them by random ones.
    type_loss:
        What the ``"Types"`` noiser is trained with: ``"score_entropy"`` (default),
        ``"d3pm"`` for the variational bound of D3PM, or ``"one_hot"`` for Gaussian
        diffusion of one-hot vectors, rounded at the end.  The last has no
        *type_corruption* and needs ``conditioning_input="backbone"``.
    type_vocabularies:
        ``"shared"`` (default) lets every atom have every element in *data*.
        ``"split"`` collects the elements of atoms with and without a ``FixAtoms``
        constraint separately, as for a slab and its adsorbates, and only generates
        elements of the list an atom belongs to.  Needs *mask* to be
        ``"MaskFixedPositions"`` or ``"MaskFixed"``.
    **trainer_kwargs:
        Additional keyword arguments forwarded to :func:`create_trainer`
        when *trainer* is ``None``.  Common keys: ``epochs``, ``max_time``,
        ``logger``, ``log_dir``, ``gradient_clip_val``, ``repeat_epoch``.

    Returns
    -------
    Tuple[Agedi, Dataset, Trainer]
        The trained diffusion model, the dataset, and the Lightning trainer.
    """
    from agedi.api._registry import (
        _build_type_map_from_data,
        _cell_kwargs_from_data,
        _vocabularies_from_data,
    )

    ckpt_file: Optional[str] = None
    if checkpoint is not None:
        checkpoint_path = Path(checkpoint)
        diffusion = load_diffusion(checkpoint_path)
        # Determine the actual .ckpt file for Lightning's ckpt_path so the
        # full training state (optimiser, LR-scheduler, epoch counter) is
        # restored alongside the model weights.
        if checkpoint_path.is_file() and checkpoint_path.suffix == ".ckpt":
            ckpt_file = str(checkpoint_path)
        else:
            ckpt_candidate = checkpoint_path / "checkpoints" / "last_model.ckpt"
            if not ckpt_candidate.exists():
                raise FileNotFoundError(
                    f"No checkpoint file found at '{ckpt_candidate}'. "
                    "Ensure the directory contains 'checkpoints/last_model.ckpt', "
                    "or provide a direct path to a '.ckpt' file."
                )
            ckpt_file = str(ckpt_candidate)
    else:
        # ------------------------------------------------------------------ #
        # Auto-detect type_map when a Types noiser is requested               #
        # ------------------------------------------------------------------ #
        _noiser_names = [
            n if isinstance(n, str) else type(n).__name__ for n in noisers
        ]
        has_types_noiser = any(n in ("Types", "types") for n in _noiser_names)

        type_map: Optional[List[int]] = None
        if has_types_noiser:
            detected_map = _build_type_map_from_data(data)  # [0, z1, z2, ...]
            n_detected = len(detected_map) - 1  # exclude absorbing state

            if n_classes is not None:
                if n_classes > n_detected:
                    raise ValueError(
                        f"n_classes={n_classes} exceeds the number of distinct element "
                        f"types in the training data ({n_detected}).  "
                        f"Types present: {detected_map[1:]}"
                    )
                # Keep only the first n_classes types (sorted by atomic number).
                type_map = [0] + detected_map[1 : n_classes + 1]
            else:
                type_map = detected_map

        if type_vocabularies not in ("shared", "split"):
            raise ValueError(
                "type_vocabularies must be 'shared' or 'split', "
                f"got {type_vocabularies!r}"
            )
        vocabularies: Optional[List[List[int]]] = None
        if type_vocabularies == "split":
            if mask not in ("MaskFixedPositions", "MaskFixed"):
                raise ValueError(
                    "type_vocabularies='split' needs mask='MaskFixedPositions' or "
                    "'MaskFixed', since fixed positions tell the two kinds of atoms apart."
                )
            if n_classes is not None:
                raise ValueError("n_classes requires type_vocabularies='shared'.")
            vocabularies = _vocabularies_from_data(data)

        resolved_reference_energies = _resolve_reference_energies(
            reference_energies,
            data=data,
            regressor_data=regressor_data,
            force_field=force_field,
        )

        diffusion = create_diffusion(
            model=model,
            cutoff=cutoff,
            feature_size=feature_size,
            n_blocks=n_blocks,
            n_rbf=n_rbf,
            noisers=noisers,
            sde=sde,
            conditioning=conditioning,
            conditioning_type=conditioning_type,
            time_encoding=time_encoding,
            time_dim=time_dim,
            time_scale=time_scale,
            conditioning_input=conditioning_input,
            confinement=confinement,
            force_field=force_field,
            reference_energies=resolved_reference_energies,
            force_loss=force_loss,
            huber_delta=huber_delta,
            regressor_loss_weight=regressor_loss_weight,
            loss_balance=loss_balance,
            loss_balance_momentum=loss_balance_momentum,
            conservative_forces=conservative_forces,
            lr=lr,
            lr_factor=lr_factor,
            lr_patience=lr_patience,
            weight_decay=weight_decay,
            eps=eps,
            guidance_weight=guidance_weight,
            type_map=type_map,
            prediction_type=prediction_type,
            sampler=sampler,
            loss_weighting=loss_weighting,
            fully_connected=fully_connected,
            type_corruption=type_corruption,
            type_loss=type_loss,
            vocabularies=vocabularies,
            cell_kwargs=(
                _cell_kwargs_from_data(data, cell_dof)
                if any(n in ("Cell", "cell") for n in noisers if isinstance(n, str))
                else None
            ),
        )
        ckpt_file = None

    # Kept with the model so that sampling can draw structure sizes from it.
    diffusion.n_atoms_distribution = dict(
        sorted(Counter(len(atoms) for atoms in data).items())
    )

    dataset = create_dataset(
        data,
        cutoff=cutoff,
        batch_size=batch_size,
        train_split=train_split,
        val_split=val_split,
        mask=mask,
        confinement=confinement,
        conditioning=conditioning,
        conditioning_type=conditioning_type,
        repeat=repeat,
        canonical_cell=canonical_cell,
        regressor_data=regressor_data,
        fully_connected=fully_connected,
    )

    n_parameters = sum(
        p.numel() for p in diffusion.score_model.parameters() if p.requires_grad
    )

    hparams = {
        "diffusion": diffusion.get_hparams(),
        # Metadata — not needed for model reconstruction, but useful for display.
        "noisers": list(noisers),
        "sde": sde if isinstance(sde, str) else type(sde).__name__,
        "conditioning": conditioning,
        "conditioning_type": conditioning_type,
        "confinement": list(confinement) if confinement is not None else None,
        "batch_size": batch_size,
        "train_split": train_split,
        "val_split": val_split,
        "n_train": len(dataset.train_idx),
        "n_val": len(dataset.val_idx),
        "mask": mask,
        "canonical_cell": canonical_cell,
        "n_atoms_distribution": diffusion.n_atoms_distribution,
        "gradient_clip_val": (
            trainer.gradient_clip_val
            if trainer is not None and hasattr(trainer, "gradient_clip_val")
            else trainer_kwargs.get("gradient_clip_val", 10.0)
        ),
        "n_parameters": n_parameters,
        "repeat": repeat,
        "repeat_epoch": trainer_kwargs.get("repeat_epoch"),
        "data_path": data_path,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
    } | _forcefield_hparams(diffusion) | _extract_data_info(list(data))

    _print_training_config(hparams)

    if trainer is None:
        # Clamp log_interval to the actual number of training batches to avoid
        # Lightning's "fewer batches than log_every_n_steps" warning.
        n_train_batches = max(1, math.ceil(len(dataset.train_idx) / batch_size))
        raw_interval = trainer_kwargs.get("log_interval", 10)
        trainer_kwargs["log_interval"] = min(raw_interval, n_train_batches)

        trainer_kwargs.setdefault("repeat", repeat)
        # Pass the full hparams dict so HParamsMetricLogger writes all metadata
        # to hparams.yaml, not just the diffusion architecture config.
        trainer_kwargs.setdefault("hparams", hparams)
    elif hasattr(trainer, "logger") and getattr(trainer, "logger") is not None:
        logger = getattr(trainer, "logger")
        if hasattr(logger, "log_hyperparams"):
            logger.log_hyperparams({"diffusion": diffusion.get_hparams()})

    fit_trainer = train(
        diffusion=diffusion,
        dataset=dataset,
        trainer=trainer,
        ckpt_path=ckpt_file,
        **trainer_kwargs,
    )

    return diffusion, dataset, fit_trainer


def train_from_config(
    config: Union[str, Path, Dict],
) -> Tuple["Agedi", "Dataset", Trainer]:
    """Train an AGeDi model from a YAML configuration file or dictionary.

    This is the *Hydra-style* entry point.  The configuration can be provided
    as:

    * a path to a YAML file (``str`` or :class:`~pathlib.Path`),
    * a plain Python ``dict``,
    * a Hydra / OmegaConf ``DictConfig``.

    The function loads the training data from ``config["data_path"]`` (an
    ASE-readable file) and delegates to :func:`train_from_atoms` with the
    remaining configuration values.

    The minimal required key is ``data_path``.  All other keys are optional
    and fall back to the same defaults as :func:`train_from_atoms`.

    A ready-to-edit template is shipped with the package at
    ``agedi/conf/train.yaml``.

    Parameters
    ----------
    config:
        Configuration source – a YAML file path, a ``dict``, or an OmegaConf
        ``DictConfig``.

    Returns
    -------
    Tuple[Agedi, Dataset, Trainer]
        The trained diffusion model, the dataset used, and the Lightning
        trainer.

    Examples
    --------
    Minimal Python usage::

        from agedi import train_from_config
        diffusion, dataset, trainer = train_from_config("conf/train.yaml")

    Programmatic override::

        from agedi import train_from_config
        cfg = {"data_path": "train.traj", "epochs": 50, "feature_size": 128}
        diffusion, _, _ = train_from_config(cfg)
    """
    import yaml

    # ------------------------------------------------------------------ #
    # 1. Resolve config to a plain dict                                    #
    # ------------------------------------------------------------------ #
    if isinstance(config, (str, Path)):
        config_path = Path(config)
        with open(config_path) as fh:
            cfg: Dict = yaml.safe_load(fh) or {}
    else:
        # Accept OmegaConf DictConfig transparently when hydra is present.
        try:
            from omegaconf import OmegaConf  # type: ignore[import]

            if hasattr(config, "_metadata"):
                cfg = OmegaConf.to_container(config, resolve=True)  # type: ignore[assignment]
            else:
                cfg = dict(config)
        except ImportError:
            cfg = dict(config)

    # ------------------------------------------------------------------ #
    # 2. Validate mandatory key and load data                              #
    # ------------------------------------------------------------------ #
    data_path = cfg.get("data_path")
    if data_path is None:
        raise ValueError(
            "'data_path' is required in the config but was not found. "
            "Set it to the path of your ASE-readable training data file."
        )
    from ase.io import read as ase_read

    data = ase_read(str(data_path), ":")

    # Load optional regressor-only dataset.
    regressor_data = None
    regressor_data_path = cfg.get("regressor_data_path")
    if regressor_data_path is not None:
        regressor_data = ase_read(str(regressor_data_path), ":")

    # ------------------------------------------------------------------ #
    # 3. Split config keys between train_from_atoms and create_trainer    #
    # ------------------------------------------------------------------ #
    train_kwargs: Dict = {k: cfg[k] for k in _TRAIN_FROM_ATOMS_KEYS if k in cfg}
    trainer_kwargs: Dict = {k: cfg[k] for k in _TRAINER_KEYS if k in cfg}

    # Warn about unrecognised keys (but don't error, for forward compat).
    known = _TRAIN_FROM_ATOMS_KEYS | _TRAINER_KEYS | {"data_path", "regressor_data_path"}
    unknown = set(cfg) - known
    if unknown:
        warnings.warn(
            f"train_from_config: unrecognised config keys ignored: {sorted(unknown)}",
            stacklevel=2,
        )

    return train_from_atoms(
        data,
        data_path=str(Path(data_path).resolve()),
        regressor_data=regressor_data,
        **train_kwargs,
        **trainer_kwargs,
    )
