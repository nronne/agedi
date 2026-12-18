Concepts and model behavior
===========================

Graph representation
--------------------

AGeDi uses ``AtomsGraph`` as the main data object:

- Nodes: atomic numbers (``x``) and positions (``pos``)
- Edges: neighbor graph from periodic cutoff
- Graph-level data: cell, pbc, optional confinement
- Optional masks mark atoms that are fixed during diffusion updates, entirely or only in
  position or element (see `Per-modality masks`_)

Diffusion components
--------------------

``Agedi`` combines:

- A score model (predicts scores for configured targets), built on one of several
  :doc:`backbones`
- One or more noisers (positions, types, cell)
- Optimizer/scheduler configuration for Lightning training

Supported score/noiser pairing is enforced by key matching.

Position noisers
----------------

Four position noisers are available, each with a fixed prior and noise
distribution baked in.  Choose based on the physics of your system:

.. list-table::
   :header-rows: 1
   :widths: 35 25 25 25

   * - Class / identifier
     - Prior
     - Distribution
     - Use case
   * - :class:`~agedi.diffusion.noisers.Positions` / ``"Positions"``
     - :class:`~agedi.diffusion.distributions.StandardNormal`
     - :class:`~agedi.diffusion.distributions.Normal`
     - Gas-phase (molecules, clusters)
   * - :class:`~agedi.diffusion.noisers.CellPositions` / ``"CellPositions"``
     - :class:`~agedi.diffusion.distributions.UniformCell`
     - :class:`~agedi.diffusion.distributions.Normal`
     - Periodic bulk / surface (default)
   * - :class:`~agedi.diffusion.noisers.ConfinedCellPositions` / ``"ConfinedCellPositions"``
     - :class:`~agedi.diffusion.distributions.UniformCellConfined`
     - :class:`~agedi.diffusion.distributions.TruncatedNormal`
     - Surface overlayer/adsorbate
   * - :class:`~agedi.diffusion.noisers.FractionalPositions` / ``"FractionalPositions"``
     - Uniform on the unit torus
     - Wrapped normal
     - Crystals with a generated cell

The **prior** is the distribution used to initialise atomic positions at the
start of the reverse (sampling) process.  The **distribution** is the noise
kernel applied during the forward (training) process.  The SDE can still be
chosen freely on the first three classes (default: Variance-Exploding, ``"ve"``);
``FractionalPositions`` has its own.

Discrete atom types can be diffused by adding a
:class:`~agedi.diffusion.noisers.Types` to the noiser list.

The unit cell can be diffused as well, see :doc:`variable_cell`.

Variants of element diffusion
-----------------------------

The corruption process and the loss of ``Types`` can be swapped, to measure how much
they matter:

.. list-table::
   :header-rows: 1

   * - Option
     - Value
     - Meaning
   * - ``--type_corruption``
     - ``absorbing`` (default)
     - Elements are masked
   * -
     - ``uniform``
     - Elements are replaced by random ones, at the same rate
   * - ``--type_loss``
     - ``score_entropy`` (default)
     - The network predicts ratios of marginals (Lou et al. 2024)
   * -
     - ``d3pm``
     - The network predicts the clean element; variational bound of D3PM (Austin et
       al. 2021)
   * -
     - ``one_hot``
     - Gaussian diffusion of one-hot vectors, rounded at the end, as in EDM
       (Hoogeboom et al. 2022)

Both losses work with both corruption processes, and all samplers with all variants.
``one_hot`` has a corruption process of its own and does not support inpainting.  It
needs ``--conditioning_input backbone``, because message passing has to see the noised
vectors.  Train the variants it is compared with using the same setting; otherwise the
comparison also measures where the time enters the network.

The bound of D3PM is divided into 100 steps rather than the 1000 of the paper, since its
first step, which is rare and has a large weight, made training unreliable with 1000.
For another number pass ``Types(type_map=..., loss="d3pm", d3pm_steps=...)`` as noiser.

The three losses have different scales.  With several noisers they therefore also
change the weight of the elements relative to the positions.

Sampling semantics
------------------

During sampling, required defaults depend on enabled noisers:

- ``n_atoms`` can come from explicit input, ``atomic_numbers``, or ``formula``.  It can
  also be a list with one size per structure, or ``"train"`` to draw the sizes from the
  training data; both need a model that generates the elements
- ``atomic_numbers`` are needed if type noising is not enabled and formula is not provided
- ``positions`` are needed if position noising is not enabled
- ``cell`` is needed unless a template provides it or the model generates it

If a template is provided, generated atoms are appended to template atoms and
template atoms are masked as fixed.

Per-modality masks
------------------

``graph.mask`` freezes an atom completely.  Positions and elements can also be
frozen separately:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Field
     - Freezes
     - Training option (applies to ``FixAtoms`` atoms)
   * - ``mask``
     - Position and element
     - ``--mask MaskFixed``
   * - ``mask_pos``
     - Position only; the element is diffused
     - ``--mask MaskFixedPositions``
   * - ``mask_x``
     - Element only; the position is diffused
     - ``--mask MaskFixedTypes``

A modality without its own mask uses ``mask``.  Assigning ``mask`` resets both
per-modality masks.  Once either is set, reading ``mask`` returns the atoms
frozen in *every* modality, and only those get diffusion time zero in training.

When sampling, template atoms are frozen completely unless the template carries
its own masks.  To keep a slab in place while generating its elements:

.. code-block:: python

   template = AtomsGraph.from_atoms(slab)
   template.mask_x = torch.zeros(len(slab), dtype=torch.bool)
   structures = sample(diffusion, n_samples=8, n_atoms=2, template=template)

.. note::

   With the shared ``mask``, the elements of frozen atoms still have a small
   chance (about 1 % with the default schedule) of being masked out in a
   training step.  This is unchanged from earlier releases.  An explicit
   ``mask_x`` freezes elements strictly.

Separate elements for slab and adsorbate
----------------------------------------

By default every atom can become every element in the training data, so a model of
adsorbates on alloys can put a metal into the adsorbate or adsorbate elements into the
slab.  ``--type_vocabularies split`` rules this out:

.. code-block:: console

   agedi train slabs.traj --noisers CellPositions,Types \
       --mask MaskFixedPositions --type_vocabularies split

The elements of atoms with and without ``FixAtoms`` are collected from the training data
as two lists, which may overlap.  In training and in sampling, an atom whose position is
fixed only takes elements from the first list and any other atom only from the second.
The network is told which kind an atom is.

When sampling, the atoms of a template belong to the slab, unless its ``mask_pos`` leaves
them free, and the added atoms to the adsorbate.  A slab layer that is free to move counts
as adsorbate, so fix the whole slab.  Inpainting is not supported.

Inpainting
----------

:func:`~agedi.api.inpaint` regenerates a chosen subset of atoms in an
*existing* structure, rather than generating a new structure from scratch.
It uses a second, distinct notion of "which atoms move" from the ``mask``
used for templates and ``FixAtoms`` handling above:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Field
     - Meaning
     - Behaviour
   * - ``mask`` (``freeze=``)
     - Hard-frozen
     - Never moves, at any point in the trajectory. Same mechanism as
       template / ``MaskFixed`` handling.
   * - ``inpaint_mask`` (the selection)
     - Regenerate
     - Fully re-noised (at ``t_start=1.0``) and denoised by the model like a
       from-scratch atom.

Every other atom — selected by neither — is a **known** atom: at each
reverse-diffusion step it is replaced by a fresh sample of the forward
process :math:`q(z_t \mid z_0)` of the input structure, so the whole
structure always sits at a self-consistent noise level for the score model.
Known atoms therefore visibly move over the course of the trajectory and
converge back onto their input positions (and, when a types noiser is
active, their input species) exactly as :math:`t \to \varepsilon`.
``freeze=`` atoms are a stricter subset that skip this replacement entirely
and stay bit-exact throughout.

Which atoms are selected for regeneration is controlled by
:func:`~agedi.api.select_atoms`: explicit ``indices``, ``symbols``,
``z_range``, ``sphere``, or ``from_atoms`` (reading
``atoms.arrays["inpaint_mask"]`` or the complement of any ``FixAtoms``
constraint). With none given, a random ``fraction`` of the non-fixed atoms
is selected. ``t_start`` below ``1.0`` starts from a partially-noised state
for a local rattle-and-relax refinement instead of full regeneration; the
optional ``n_resample`` / ``jump_length`` parameters enable RePaint-style
resampling (`Lugmayr et al. 2022 <https://arxiv.org/abs/2201.09865>`_) to
better harmonize the regenerated region with its surroundings, at the cost
of extra score-model evaluations.

.. code-block:: python

   from agedi import inpaint, load_diffusion
   from ase.io import read

   diffusion = load_diffusion("logs/agedi/version_0")
   atoms = read("structure.traj")

   structures = inpaint(diffusion, atoms, symbols=["O"], n_samples=4, steps=500)

Training outputs
----------------

By default, training writes to ``logs/agedi/version_x``, where ``agedi`` is the run name
set by ``name``:

- ``hparams.yaml``: run hyperparameters and data metadata
- ``checkpoints/``: model checkpoints

``load_diffusion`` reconstructs the model from these artifacts.

Guidance during sampling
------------------------

Two kinds of guidance can be added to a trained model without training it again:

- **Force-field guidance** pulls samples towards low-energy geometries, using the force
  field trained with ``force_field=True``.  See :doc:`tutorial/cli`.
- **Novelty guidance** pushes samples away from structures that have been found already,
  and from each other.  See :ref:`novelty-guidance`.

Property conditioning
---------------------

The score model can be conditioned on a per-structure scalar or integer
property so that sampling can be steered towards a target value (e.g.
formation energy or band gap).  Use the ``conditioning`` parameter (CLI:
``--conditioning``) to specify the property name and
``conditioning_type`` (CLI: ``--conditioning_type``) to choose between
``"scalar"`` (continuous, default) and ``"integer"`` (discrete) encoding.

The property value is looked up from ``atoms.info[conditioning]`` or
``atoms.get_<conditioning>()`` for each training structure.  At sampling
time pass the target value in the ``property`` dict:

.. code-block:: python

   structures = sample(diffusion, n_samples=10, formula="Pd4O4",
                       property={"energy": -3.5})

Data augmentation (cell repeat)
---------------------------------

For periodic systems it can be beneficial to augment the training data by
tiling each structure along the first two cell vectors.  Enable this with
``repeat`` (CLI: ``--repeat``) and set the epoch interval at which the
repetition level increases with ``repeat_epoch`` (CLI: ``--repeat_epoch``).

For example, ``repeat=3, repeat_epoch=50`` starts training on the original
cells, increases to 2×2×1 at epoch 50, then to 3×3×1 at epoch 100.

