YAML-based training
===================

The ``agedi train`` command accepts either a trajectory file **or** a YAML
configuration file as its first argument, so you can choose whichever workflow
suits your project.

Quick start
-----------

1. Copy the bundled template::

      cp $(python -c "import agedi; import pathlib; print(pathlib.Path(agedi.__file__).parent / 'conf' / 'train.yaml')") my_train.yaml

2. Edit ``my_train.yaml`` (at minimum set ``data_path``).

3. Run training::

      agedi train my_train.yaml

4. Override individual keys without editing the file::

      agedi train my_train.yaml feature_size=128 epochs=200 noisers=CellPositions

Configuration file reference
-----------------------------

A fully annotated template is reproduced below. Every key has a sensible
default so you only need to set the values that differ from those defaults.

.. code-block:: yaml

   # ---------------------------------------------------------------------------
   # Data
   # ---------------------------------------------------------------------------
   data_path: /path/to/train.traj   # Required – ASE-readable file

   # Optional separate dataset used exclusively for regressor (force-field) training.
   # Structures here are only forwarded through the regressor loss, never the diffusion
   # loss.  Useful for non-equilibrium structures (e.g. from MD or NEB).
   regressor_data_path: null        # Optional – ASE-readable file

   # Run directory or .ckpt file to continue training from.  null = start from scratch.
   checkpoint: null

   # ---------------------------------------------------------------------------
   # Score-model architecture
   # ---------------------------------------------------------------------------
   model: PaiNN          # PaiNN, GemNet, CSPNet, MACE, UMA or UMA-frozen
   cutoff: 6.0           # Neighbour-list cutoff in Å
   feature_size: 64      # Embedding / feature dimension
   n_blocks: 4           # Number of interaction blocks
   n_rbf: 30             # Number of radial basis functions

   # Where the diffusion time and property conditioning enter the network:
   #   heads    : appended to the finished atom features
   #   backbone : mixed into the atom embeddings, before message passing
   # null = the default of the model (backbone for GemNet and CSPNet, else heads)
   conditioning_input: null

   # Encoding of the diffusion time: simple (one sine and cosine) | sinusoidal
   time_encoding: simple
   time_dim: 128         # Size of the sinusoidal encoding
   time_scale: 1000.0    # Factor on the time in the sinusoidal encoding (MatterGen: 1)

   # ---------------------------------------------------------------------------
   # Diffusion / noiser configuration
   # ---------------------------------------------------------------------------
   noisers:
     - CellPositions    # One or more of:
                        #   Positions               : StandardNormal prior + Normal (gas-phase clusters)
                        #   CellPositions           : UniformCell prior + Normal (periodic bulk/surface)
                        #   ConfinedCellPositions   : UniformCellConfined prior + TruncatedNormal (Z-confined)
                        #   FractionalPositions     : fractional coordinates on the unit torus (variable cells)
                        #   Cell                    : unit cell, used with FractionalPositions
                        #   Types                   : discrete atom-type diffusion

   # SDE for position noisers.
   #   ve : Variance-Exploding SDE (default)
   #   vp : Variance-Preserving SDE
   sde: ve

   # Property conditioning (optional).  Set to "none" to disable.
   conditioning: none
   conditioning_type: scalar   # scalar | integer

   # Z-confinement range [z_min, z_max] in Å – null to disable.
   # Required when using the 'ConfinedCellPositions' noiser.
   confinement: null

   # Train a force-field alongside the diffusion score.
   # Set to true when training data contains per-atom DFT forces and you want to
   # use force-field guidance during sampling.
   force_field: false

   # Per-species reference energies subtracted from the energy target (force_field
   # only).  'auto' fits them from the training data, null disables them, or give
   # explicit values keyed by chemical symbol / atomic number.
   reference_energies: auto

   # Loss for the forces head: huber (default) | mse | mae, and the Huber
   # transition point in eV/Å. Applies to the derived forces too when
   # conservative_forces is enabled.
   force_loss: huber
   huber_delta: 0.01

   # Absolute weight of the force-field loss:
   #   loss = diffusion_loss + regressor_loss_weight * regressor_loss
   regressor_loss_weight: 1.0

   # Relative split between the diffusion and force-field losses, e.g. "80:20".
   # Each term is normalised by a running estimate of its own magnitude first,
   # so the same split transfers between systems.  null = use the absolute
   # regressor_loss_weight above.
   loss_balance: null
   loss_balance_momentum: 0.99

   # Derive forces as -dE/dR by autograd through the energy head instead of a
   # dedicated forces head (force_field only). Guarantees energy/force
   # consistency at the cost of a backward pass on every regressor call.
   conservative_forces: false

   # Part of the cell generated by the Cell noiser: full | inplane | frozen
   cell_dof: full

   # Number of element-type classes for the Types noiser (excluding the absorbing
   # state at index 0).  When null, all distinct element types in the training data
   # are used automatically.  Only relevant when 'Types' is in noisers.
   n_classes: null

   # Corruption process and loss of the Types noiser.
   #   type_corruption : absorbing (mask elements) | uniform (replace by random ones)
   #   type_loss       : score_entropy | d3pm | one_hot
   # one_hot diffuses one-hot vectors with Gaussian noise.  It requires
   # type_corruption: null and conditioning_input: backbone.
   type_corruption: null  # null = absorbing
   type_loss: score_entropy

   # Elements that Types can give an atom:
   #   shared : all in the training data
   #   split  : separate lists for atoms with and without FixAtoms (slab and adsorbate);
   #            needs mask: MaskFixedPositions or MaskFixed
   type_vocabularies: shared

   # ---------------------------------------------------------------------------
   # Dataset splits and augmentation
   # ---------------------------------------------------------------------------
   batch_size: 64
   train_split: 0.9      # Fraction (float) or absolute count (int) for training
   val_split: 0.1        # Fraction (float) or absolute count (int) for validation
   mask: none            # Masking strategy: none | MaskFixed | MaskFixedPositions | MaskFixedTypes
   canonical_cell: false # Store cells in canonical lower-triangular form
   repeat: null          # Number of repetition levels (null = disabled)
   repeat_epoch: null    # Epochs between repetition-level increases

   # ---------------------------------------------------------------------------
   # Optimiser
   # ---------------------------------------------------------------------------
   lr: 0.0001
   lr_factor: 0.95
   lr_patience: 100
   weight_decay: 0.0
   eps: 0.00001
   guidance_weight: -1.0

   # ---------------------------------------------------------------------------
   # Trainer / logging
   # ---------------------------------------------------------------------------
   epochs: -1            # -1 = unlimited (stop by max_time or manually)
   max_time: 24          # Wall-clock limit in hours (null = no limit)
   gradient_clip_val: 10.0

   logger: tensorboard   # tensorboard | wandb
   log_dir: logs
   project: agedi        # WandB project name
   name: agedi           # WandB run display name
   log_interval: 10
   progress_bar: false

Noiser selection
----------------

The ``noisers`` list controls what is diffused. Choose based on your system:

.. list-table::
   :header-rows: 1
   :widths: 35 25 25 25

   * - Noiser
     - Prior
     - Distribution
     - Use case
   * - ``Positions``
     - StandardNormal
     - Normal
     - Gas-phase (molecules, clusters)
   * - ``CellPositions``
     - UniformCell
     - Normal
     - Periodic bulk / surface (default)
   * - ``ConfinedCellPositions``
     - UniformCellConfined
     - TruncatedNormal
     - Surface overlayer/adsorbate
   * - ``FractionalPositions``
     - Uniform on the unit torus
     - Wrapped normal
     - Crystals, with ``Cell`` to generate the cell

``Cell`` generates the unit cell and ``Types`` the elements.  See :doc:`../variable_cell`.

You can combine position and type noisers, e.g.:

.. code-block:: yaml

   noisers:
     - CellPositions
     - Types

Example: crystals with their cell
---------------------------------

.. code-block:: yaml

   data_path: crystals.traj

   model: GemNet
   feature_size: 128

   noisers:
     - FractionalPositions
     - Cell
     - Types
   cell_dof: full   # inplane for 2D materials

   max_time: 24     # hours

Example: surface system with Z-confinement
------------------------------------------

.. code-block:: yaml

   data_path: PdO_training_data.traj

   noisers:
     - ConfinedCellPositions

   confinement: [2.0, 10.0]
   mask: MaskFixed

   max_time: 3      # hours
   feature_size: 64
   n_blocks: 4

Train with:

.. code-block:: console

   agedi train surface.yaml

Override the time limit on the fly:

.. code-block:: console

   agedi train surface.yaml max_time=6

Using ``train_from_config`` from Python
----------------------------------------

The same YAML file can be used directly from Python:

.. code-block:: python

   from agedi import train_from_config

   diffusion, dataset, trainer = train_from_config("my_train.yaml")

Programmatic overrides are also supported by passing a dict:

.. code-block:: python

   from agedi import train_from_config

   cfg = {
       "data_path": "train.traj",
       "noisers": ["CellPositions"],
       "feature_size": 128,
       "max_time": 6,
   }
   diffusion, dataset, trainer = train_from_config(cfg)
