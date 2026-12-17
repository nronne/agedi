Python API workflow
===================

This page shows the script-based workflow using functions from
:mod:`agedi.functional`, re-exported at the top-level :mod:`agedi` package.
Using the functional API allows for more customisation than relying on
the CLI.

Position noisers
----------------

Choose the noiser that matches your system type:

.. list-table:: Position noisers
   :header-rows: 1
   :widths: 35 25 25 25

   * - Noiser string / class
     - Prior
     - Distribution
     - Use case
   * - ``"Positions"`` / :class:`~agedi.diffusion.noisers.Positions`
     - StandardNormal
     - Normal
     - Gas-phase (molecules, clusters)
   * - ``"CellPositions"`` / :class:`~agedi.diffusion.noisers.CellPositions`
     - UniformCell
     - Normal
     - Periodic bulk / surface (default)
   * - ``"ConfinedCellPositions"`` / :class:`~agedi.diffusion.noisers.ConfinedCellPositions`
     - UniformCellConfined
     - TruncatedNormal
     - Surface overlayer/adsorbate
   * - ``"FractionalPositions"`` / :class:`~agedi.diffusion.noisers.FractionalPositions`
     - Uniform on the unit torus
     - Wrapped normal
     - Crystals, with ``"Cell"`` to generate the cell

Add ``"Types"`` to generate the elements as well.


Training
---------

Here we show the same example as with the CLI, using
:func:`~agedi.functional.train_from_atoms`.

.. code-block:: python

   from ase.io import read
   from agedi import train_from_atoms

   data = read("training_data.traj", ":")

   diffusion, dataset, trainer = train_from_atoms(
       data,
       noisers=("ConfinedCellPositions",),
       mask="MaskFixed",
       confinement=(2.0, 10.0),
       max_time=2,  # hours
       log_dir="logs",
   )

.. note::

   On macOS and Windows, put the contents of a script under
   ``if __name__ == "__main__":``.  The processes that load the data run the script again.

Generating crystals
-------------------

With ``"FractionalPositions"``, ``"Cell"`` and ``"Types"`` the model generates the cell and
the elements too, and needs no more input than the number of atoms:

.. code-block:: python

   from ase.io import read, write
   from agedi import sample, train_from_atoms

   diffusion, dataset, trainer = train_from_atoms(
       read("crystals.traj", ":"),
       noisers=("FractionalPositions", "Cell", "Types"),
       cell_dof="full",     # "inplane" for 2D materials
       max_time=24,
   )

   structures = sample(diffusion, n_samples=100, n_atoms="train")
   write("sampled.traj", structures)

``n_atoms="train"`` draws the sizes from the training data.  A list gives every structure
its own size.  See :doc:`/variable_cell` for the method and its limitations, and
:doc:`/mattergen` to start from the published MatterGen models instead.

Freezing only positions or only elements
----------------------------------------

``mask="MaskFixedPositions"`` and ``mask="MaskFixedTypes"`` freeze one aspect of the
``FixAtoms`` atoms in training.  In sampling, set ``mask_pos`` or ``mask_x`` on the template.
This decorates a slab, keeping its atoms in place while generating their elements:

.. code-block:: python

   import torch
   from agedi import AtomsGraph, sample

   template = AtomsGraph.from_atoms(slab)
   template.mask_x = torch.zeros(len(slab), dtype=torch.bool)   # False: generated
   structures = sample(diffusion, n_samples=8, n_atoms=2, template=template)

See :doc:`/concepts` for the rules.

Force-field training with a regressor dataset
----------------------------------------------

To train a force-field head alongside the diffusion model, pass
``force_field=True``.  You can additionally supply a separate
``regressor_data`` sequence of :class:`~ase.Atoms` objects that will be used
*only* to train the force-field head (not the diffusion score).  This is
useful for non-equilibrium structures that carry informative forces but would
be unsuitable as diffusion training targets:

.. code-block:: python

   from ase.io import read
   from agedi import train_from_atoms

   equilibrium = read("training_data.traj", ":")
   nonequilibrium = read("nonequilibrium.traj", ":")

   diffusion, dataset, trainer = train_from_atoms(
       equilibrium,
       force_field=True,
       regressor_data=nonequilibrium,
       noisers=("ConfinedCellPositions",),
       mask="MaskFixed",
       confinement=(2.0, 10.0),
   )

Using :func:`~agedi.functional.create_dataset` directly:

.. code-block:: python

   from ase.io import read
   from agedi import create_dataset

   dataset = create_dataset(
       read("training_data.traj", ":"),
       mask="MaskFixed",
       confinement=(2.0, 10.0),
       regressor_data=read("nonequilibrium.traj", ":"),
   )

More detailed workflow
-----------------------

Here we show a more detailed example setting up the diffusion model,
the dataset and the trainer individually.

.. code-block:: python

   from ase.io import read
   from agedi import create_diffusion, create_dataset, create_trainer, train

   data = read("training_data.traj", ":")

   diffusion = create_diffusion(
       noisers=("ConfinedCellPositions",),
   )

   dataset = create_dataset(
       data,
       mask="MaskFixed",
       confinement=(2.0, 10.0)
   )

   trainer = create_trainer(
       max_time=2,  # hours
       log_dir="logs"
   )

   train(diffusion, dataset, trainer=trainer)

Sampling with template
-----------------------

To sample from a trained model:

.. code-block:: python

   from ase.io import read, write
   from agedi import load_diffusion, sample, AtomsGraph

   diffusion = load_diffusion("logs/agedi/version_0")

   template = AtomsGraph.from_atoms(read("template.traj"), confinement=(2.0, 10.0))

   structures = sample(
       diffusion,
       n_samples=12,
       formula="X2Y3",
       template=template,
       confinement=(2.0, 10.0),
       steps=500,
   )

   write("sampled.traj", structures)

Similar to the CLI, this samples using the ``last_model.ckpt`` checkpoint found in
``logs/agedi/version_0``. To use a different one, pass it as ``checkpoint``:

.. code-block:: python

   diffusion = load_diffusion(
       "logs/agedi/version_0",
       checkpoint="logs/agedi/version_0/checkpoints/best_model.ckpt",
   )

If the model was trained with a cutoff above 6 Å, also pass ``cutoff`` to
:func:`~agedi.functional.sample`, see :ref:`the note on cutoffs <sampling-cutoff>`.


Inpainting
-----------

:func:`~agedi.functional.inpaint` regenerates a chosen subset of atoms in an
*existing* structure, rather than generating a new structure from scratch.
Selected atoms are noised and regenerated like a from-scratch atom; every
other atom is, at each reverse-diffusion step, replaced by a fresh sample of
the forward process of the input structure, so the whole batch stays at a
self-consistent noise level and those atoms converge back onto their input
positions (and species, when a types noiser is active) exactly:

.. code-block:: python

   from ase.io import read, write
   from agedi import load_diffusion, inpaint

   diffusion = load_diffusion("logs/agedi/version_0")
   atoms = read("structure.traj")

   structures = inpaint(
       diffusion,
       atoms,
       symbols=["O"],      # regenerate every oxygen atom
       n_samples=4,
       steps=500,
   )

   write("inpainted.traj", structures)

Which atoms are regenerated is controlled by
:func:`~agedi.functional.select_atoms` — ``indices``, ``symbols``,
``z_range``, ``sphere``, or ``from_atoms`` combine by union; with none given,
a random ``fraction`` (default ``0.25``) of the atoms not held by a
``FixAtoms`` constraint is selected:

.. code-block:: python

   # A defect region around a specific site
   structures = inpaint(
       diffusion, atoms,
       sphere=(atoms.positions[12], 3.0),
       n_samples=4, steps=500,
   )

   # Default: random 25% of the non-fixed atoms, reproducible via seed
   structures = inpaint(diffusion, atoms, n_samples=4, steps=500, seed=0)

   # Same 25%, but as one spatially-connected cluster instead of scattered atoms
   structures = inpaint(
       diffusion, atoms, fraction=0.25, contiguous=True, seed=0,
       n_samples=4, steps=500,
   )

``contiguous=True`` only changes the ``fraction`` fallback (it has no effect
when another selection criterion is given): instead of a scattered random
subset, it grows a single connected blob — one random seed atom, then
repeatedly whichever remaining candidate is closest to the growing cluster
— useful for a localized defect region without having to know its center
and radius up front the way ``sphere`` requires.

Other parameters worth knowing:

- ``freeze``: atom indices (or a bool mask) to hard-freeze in addition to the
  regenerated selection — these never move at all. Must not overlap the
  selection.
- ``t_start`` (default ``1.0``): starting diffusion time. Values below
  ``1.0`` start from a partially-noised state for local rattle-and-relax
  refinement instead of full regeneration of the selected region.
- ``n_resample`` / ``jump_length`` (default ``1`` / ``1``): optional
  RePaint-style resampling (`Lugmayr et al. 2022
  <https://arxiv.org/abs/2201.09865>`_) that re-noises and re-denoises each
  step several times, at the cost of extra score-model evaluations, to
  better harmonize the regenerated region with its surroundings.
- ``sampler`` / ``sampler_kwargs``: the *inner* reverse-diffusion algorithm
  wrapped by the inpainting logic — the same choices as :func:`~agedi.functional.sample`
  (see :ref:`Choosing a sampler <choosing-a-sampler>` below), including the
  force-field augmented ``"ffpc"`` sampler. ``compile=True``
  is not supported, since the compiled path bypasses samplers entirely.
- ``ff_guidance``: a :class:`~agedi.diffusion.ForcefieldGuidanceConfig`
  (requires a model trained with ``force_field=True``; see :doc:`cli` for the
  ``--ff_guidance`` CLI option and field reference) works during inpainting
  too — it only ever nudges the selected/regenerated atoms; known atoms stay
  on their reference trajectory regardless of guidance strength.

Batching multiple structures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass a **list** of :class:`~ase.Atoms` as ``atoms`` to inpaint several
different structures together in one batch — for GPU throughput, not for
per-structure customization. They need not share atom count, composition, or
cell. Every selection argument (``indices``, ``symbols``, ``z_range``,
``sphere``, ``from_atoms``, ``fraction``, ``freeze``) is a single spec,
re-resolved independently against each structure — ``symbols=["O"]``
regenerates every oxygen in every structure, ``indices=[0]`` selects atom 0
in each, and so on. ``n_samples`` becomes *samples per structure*, and the
result is grouped one sub-list per input structure, in input order:

.. code-block:: python

   structures = [read("a.traj"), read("b.traj"), read("c.traj")]

   results = inpaint(diffusion, structures, symbols=["O"], n_samples=4, steps=500)

   # results[i] is the list of 4 samples for structures[i]
   write("inpainted_a.traj", results[0])

A single (non-list) ``atoms`` argument keeps the flat-list return shape shown
above — the grouped-list shape only applies when ``atoms`` is a list.


.. _choosing-a-sampler:

Choosing a sampler
-------------------

Pass ``sampler`` to :func:`~agedi.functional.sample` to select the
reverse-diffusion algorithm:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``sampler``
     - Description
   * - ``None`` (default)
     - Euler–Maruyama (EM): one score evaluation per step
   * - ``"em"``
     - Euler–Maruyama (explicit alias)
   * - ``"ancestral"``
     - Ancestral sampling, as in DDPM and MatterGen: samples the previous state given
       the predicted clean structure.  Optionally with MatterGen's Langevin corrector
   * - ``"pc"``
     - Predictor-corrector: EM predictor + Langevin corrector steps at t_{i-1}
   * - ``"heun"``
     - 2nd-order stochastic (Karras et al. 2022): two score evaluations per step
   * - ``"ddim"``
     - Deterministic probability-flow ODE: no noise, except for the choice of elements
   * - ``"heun_ode"``
     - 2nd-order deterministic ODE (Heun's method on the PF-ODE)
   * - ``"ffpc"``
     - Force-field augmented predictor-corrector (requires a force-field head)

.. code-block:: python

   structures = sample(diffusion, n_samples=10, formula="Pd2O2",
                       template=template, sampler="heun", steps=200)

Additional keyword arguments are passed via ``sampler_kwargs``:

.. code-block:: python

   structures = sample(
       diffusion, n_samples=10, formula="Pd2O2", template=template,
       sampler="pc",
       sampler_kwargs=dict(corrector_steps=3, corrector_step_size=1e-3),
   )

The sampler of MatterGen takes a Langevin corrector step before every ancestral step,
for positions and cell but not elements:

.. code-block:: python

   structures = sample(
       diffusion, n_samples=10, n_atoms="train", steps=1000, eps=1e-3,
       sampler="ancestral",
       sampler_kwargs=dict(corrector_steps=1, snr_positions=0.4, snr_cell=0.2),
   )

It sets its step size from the ratio of the norms of noise and score, averaged over the
batch.  The corrector of ``"pc"`` is different: it runs after the predictor, has a fixed
step size, takes steps of the reverse SDE, and also changes elements.

You can also pass a :class:`~agedi.diffusion.samplers.Sampler` instance
directly instead of a string alias:

.. code-block:: python

   from agedi.diffusion.samplers import HeunSampler

   sampler = HeunSampler(diffusion.score_model, diffusion.noisers)
   structures = sample(diffusion, n_samples=10, formula="Pd2O2",
                       template=template, sampler=sampler)

Force-field augmented sampling (``ffpc``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``ffpc`` sampler blends the neural score with the force-field gradient
during the corrector phase:

.. math::

   \tilde{s}(x, t) = (1 - f(t))\,s_\theta(x) + f(t)\,F(x)

where :math:`f(t) = (1-t)^\zeta`.  It optionally runs additional Langevin
dynamics after the last diffusion step via ``terminal_steps``.

Terminal dynamics respect ``confinement``: atoms are kept inside the z-slab and
bounce off its walls, and frozen (masked) template atoms never move.

``ffpc`` requires a model trained with a forces head.  Without one there is no
force field to blend or to drive the terminal dynamics, so the sampler warns
and degrades to plain predictor-corrector sampling: ``mixing_zeta`` is ignored
and no terminal steps run, leaving saved trajectories short by exactly
``1 + terminal_steps`` frames.  If your trajectories are missing their terminal
frames, check that the model actually has a regressor head.

.. code-block:: python

   from agedi import load_diffusion, sample

   diffusion = load_diffusion("logs/agedi/version_0")

   # EM predictor + force-field augmented Langevin corrector
   structures = sample(
       diffusion, n_samples=10, formula="Pd2O2", template=template,
       sampler="ffpc",
       sampler_kwargs=dict(corrector_steps=1, mixing_zeta=1.0),
   )

   # Add overdamped Langevin terminal steps for extra relaxation at 300 K
   structures = sample(
       diffusion, n_samples=10, formula="Pd2O2", template=template,
       sampler="ffpc",
       sampler_kwargs=dict(
           corrector_steps=0,
           terminal_steps=200,
           terminal_dynamics="overdamped",
           temperature=0.026,          # eV ≈ 300 K
           # terminal_step_size auto-selected (1e-3, T-independent)
       ),
   )

   # BAOAB Langevin MD terminal steps with real atomic masses
   structures = sample(
       diffusion, n_samples=10, formula="Pd2O2", template=template,
       sampler="ffpc",
       sampler_kwargs=dict(
           corrector_steps=0,
           terminal_steps=500,
           terminal_dynamics="langevin_md",
           temperature=0.026,          # eV ≈ 300 K
           # terminal_step_size auto-selected (1.0 fs for eV/Å models)
           # terminal_friction  auto-selected (γ·dt = 0.1)
       ),
       save_trajectory=True,           # includes bridge + terminal frames
   )

With ``save_trajectory=True`` the returned list contains one trajectory per
sample.  Each trajectory has ``steps + 1 + terminal_steps`` frames: the
pre-step diffusion frames, a bridge frame (the denoised structure before
terminal dynamics), and then the terminal step frames.

Full list of ``ffpc`` kwargs:

- ``corrector_steps`` (default ``1``): corrector iterations per diffusion step
- ``corrector_step_size`` (default ``1e-3``): Langevin corrector step size
- ``mixing_zeta`` (default ``1.0``): mixing schedule exponent
- ``temperature`` (default ``1.0``): temperature for terminal dynamics
- ``terminal_steps`` (default ``0``): post-diffusion terminal steps; ``0`` disables
- ``terminal_dynamics`` (default ``"overdamped"``): ``"overdamped"`` or ``"langevin_md"``
- ``terminal_step_size`` (default ``None``): auto-selected per mode
- ``terminal_friction`` (default ``None``): auto-selected (``langevin_md`` only)


.. _saving-every-step:

Saving every sampling step
---------------------------

``save_trajectory=True`` records one frame per outer reverse-diffusion step,
plus any ffpc terminal-dynamics frames and post-diffusion relaxation frames.
Langevin corrector sub-steps happen *inside* one outer step and are not
recorded by default — with ``corrector_steps=5`` you still get one frame per
diffusion step.

Add ``save_corrector_frames=True`` to record those too:

.. code-block:: python

   trajectories = sample(
       diffusion,
       n_samples=4,
       formula="Pd4O4",
       steps=200,
       sampler="ffpc",
       sampler_kwargs=dict(
           corrector_steps=5,
           terminal_steps=200,
           terminal_dynamics="langevin_md",
           temperature=0.026,
       ),
       save_trajectory=True,
       save_corrector_frames=True,
   )

Each outer step then contributes ``1 + corrector_steps`` frames — the state
entering the step, the post-predictor state, and each corrector state — so a
run has ``steps * (1 + corrector_steps) + 1`` frames, plus
``1 + terminal_steps`` when terminal dynamics are active.  For the example
above that is ``200 * 6 + 1 + 200 = 1401`` frames per sample, versus ``401``
without corrector capture.

Because capture multiplies trajectory length by roughly the corrector count,
it is off by default.  Turn it on when you need to inspect the Langevin
relaxation itself — for instance when diagnosing a ``corrector_step_size``
that is too large — rather than for routine production runs.


Force-field training and prediction
-------------------------------------

To train a forces prediction head alongside the diffusion model, pass
``force_field=True`` to :func:`~agedi.functional.train_from_atoms`.  The
training data must include per-atom forces and total energy (e.g. from a
DFT calculation loaded via ASE):

.. code-block:: python

   from ase.io import read
   from agedi import train_from_atoms

   data = read("training_data.traj", ":")  # must contain forces and energy

   diffusion, dataset, trainer = train_from_atoms(
       data,
       noisers=("ConfinedCellPositions",),
       mask="MaskFixed",
       confinement=(2.0, 10.0),
       force_field=True,
       max_time=2,
   )

**Per-species reference energies**

Total DFT energies are dominated by a large composition-dependent offset that
carries no structural information.  By default (``reference_energies="auto"``)
AGeDi fits per-species reference energies :math:`E^0_Z` from the training data
by linear least squares on

.. math::

   E_\text{total} \approx \sum_Z n_Z E^0_Z

and subtracts them from the energy target, so the network only has to learn the
much smaller residual.  The offset is applied *inside* the energy head, so
predicted energies stay on the absolute scale of the training data.

Supply your own values (e.g. isolated-atom energies) with a mapping keyed by
chemical symbol or atomic number, or pass ``None`` to disable the subtraction:

.. code-block:: python

   diffusion, dataset, trainer = train_from_atoms(
       data,
       force_field=True,
       reference_energies={"Pd": -3.72, "O": -4.95},   # or "auto" / None
   )

**Force loss**

The forces head is trained with a Huber loss by default: quadratic below
``huber_delta`` (in eV/Å) and linear above it, so a handful of large force
labels cannot dominate the gradient.  Both settings are configurable:

.. code-block:: python

   diffusion, dataset, trainer = train_from_atoms(
       data,
       force_field=True,
       force_loss="huber",   # "huber" (default) | "mse" | "mae"
       huber_delta=0.01,     # eV/Å
   )

**Balancing the force field against the diffusion loss**

There are two ways to trade the objectives off against each other.

*Absolute weight.*  ``regressor_loss_weight`` (:math:`w`, default ``1.0``)
scales the force-field term directly:

.. math::

   \mathcal{L} = \mathcal{L}_\text{diffusion}
                 + w \, \mathcal{L}_\text{regressor}

.. code-block:: python

   diffusion, dataset, trainer = train_from_atoms(
       data, force_field=True, regressor_loss_weight=10.0,
   )

The catch is that a good value depends on how large the two losses happen to
be, which varies with the system, the units of the labels, and the noise
schedule — so a weight tuned on one dataset rarely transfers to another.

*Relative split.*  ``loss_balance`` states the split you want — 50/50, 80/20 —
and divides each term by a running estimate of its own magnitude before
applying the fractions:

.. math::

   \mathcal{L} = w_d \frac{\mathcal{L}_\text{diffusion}}{s_d}
               + w_r \frac{\mathcal{L}_\text{regressor}}{s_r},
   \qquad w_d + w_r = 1

Since both normalised terms sit near one, each contributes its requested share
of the total whatever the raw scales are, and the same setting carries over to
a different system:

.. code-block:: python

   diffusion, dataset, trainer = train_from_atoms(
       data,
       force_field=True,
       loss_balance="80:20",   # or "50:50", (0.8, 0.2), or 0.2
   )

:math:`s_d` and :math:`s_r` are detached exponential moving averages
(``loss_balance_momentum``, default ``0.99``) updated only on training batches,
so validation loss stays comparable across epochs.  The achieved split is
logged each step as ``train/diffusion_fraction`` and
``train/regressor_fraction``; individual step values fluctuate because the
diffusion loss varies strongly with the sampled diffusion time, but they
average to the requested fractions.

Two consequences worth knowing:

* Balancing normalises the *magnitude* of each loss, not its gradient norm.
  The two coincide only when the terms have comparable curvature.
* The total loss becomes O(1) regardless of the raw scales, which changes the
  effective learning rate and how ``gradient_clip_val`` bites compared with an
  unbalanced run.  Treat the learning rate as needing a fresh look when
  switching a run over to ``loss_balance``.

**Conservative forces**

By default the forces are predicted by a dedicated head, independently of the
energy — so they are not guaranteed to be the gradient of the predicted
energy. Passing ``conservative_forces=True`` instead derives the forces as
:math:`F = -\partial E/\partial R` by differentiating the energy prediction,
which guarantees energy/force consistency and lets the force labels also
train the energy surface. It drops the forces head entirely, so it cannot be
combined with an explicit ``force_loss``/``huber_delta`` setup for a separate
head — those options simply apply to the derived forces instead:

.. code-block:: python

   diffusion, dataset, trainer = train_from_atoms(
       data,
       force_field=True,
       conservative_forces=True,
   )

Conservative forces require a backward pass through the energy head on every
regressor call, which roughly doubles the cost of force-field guided sampling
(``ff_guidance``) and post-diffusion relaxation. Prediction and training cost
increase similarly but are usually a minor fraction of total runtime.

Once trained, use :func:`~agedi.functional.predict` to run energy and force
predictions on existing structures.  The results are returned as ASE
:class:`~ase.Atoms` objects with a
:class:`~ase.calculators.singlepoint.SinglePointCalculator` attached:

.. code-block:: python

   from ase.io import read, write
   from agedi import load_diffusion, predict

   diffusion = load_diffusion("logs/agedi/version_0")

   structures = read("structures.traj", index=":")
   predicted = predict(diffusion, structures)

   # Access predictions on the first structure
   print(predicted[0].get_potential_energy())  # eV
   print(predicted[0].get_forces())            # eV/Å

   write("predicted.traj", predicted)

:func:`~agedi.functional.predict` also accepts the grouped ``List[List[Atoms]]``
shape that :func:`~agedi.functional.inpaint` returns for a list of input
structures, and returns predictions grouped the same way — so the output of a
multi-structure ``inpaint(...)`` call can be passed straight into ``predict(...)``
without flattening it first.

Relaxation
~~~~~~~~~~~

:func:`~agedi.functional.relax` mirrors :func:`~agedi.functional.predict` --
same model requirement, same batching, same cutoff resolution, same flat or
grouped input/output shapes -- but instead of only evaluating energy and
forces, it moves the atoms: batched L-BFGS steps (as ``ase.optimize.LBFGS``
would take) using forces from the regressor.  Each structure in a batch is
optimised by its own L-BFGS instance and drops out as soon as its own maximum
force falls below ``fmax``, so a slow structure never perturbs one that has
already converged.  Atoms held by an ASE ``FixAtoms`` constraint on the input
structure stay frozen — the one behavioural difference from ``predict``,
since freezing is meaningless when nothing moves:

.. code-block:: python

   from ase.io import read, write
   from agedi import load_diffusion, relax

   diffusion = load_diffusion("logs/agedi/version_0")

   structures = read("structures.traj", index=":")
   relaxed = relax(diffusion, structures, steps=200, fmax=0.05)

   print(relaxed[0].get_potential_energy())  # eV, at the relaxed geometry
   write("relaxed.traj", relaxed)

With ``trajectory=True``, ``relax`` returns the full optimiser trajectory of
every structure (one list of :class:`~ase.Atoms` per input structure,
starting at the input geometry) instead of only the final frame.

Like ``predict``, ``relax`` accepts the grouped shape ``inpaint`` returns for
a list of input structures, so a multi-structure inpainting result can be
relaxed (and then predicted on) without flattening:

.. code-block:: python

   samples = inpaint(diffusion, structures, symbols=["O"], n_samples=4)
   relaxed = relax(diffusion, samples)      # same grouping as samples
   predicted = predict(diffusion, relaxed)  # same grouping again


Core public functions
----------------------

- :func:`~agedi.functional.create_diffusion`
- :func:`~agedi.functional.create_dataset`
- :func:`~agedi.functional.create_trainer`
- :func:`~agedi.functional.train`
- :func:`~agedi.functional.train_from_atoms`
- :func:`~agedi.functional.train_from_config`
- :func:`~agedi.functional.load_diffusion`
- :func:`~agedi.functional.predict`
- :func:`~agedi.functional.relax`
- :func:`~agedi.functional.sample`
- :func:`~agedi.functional.inpaint`
- :func:`~agedi.functional.select_atoms`
- :func:`~agedi.functional.load_mattergen`
- :func:`~agedi.functional.convert_mattergen`
- :func:`~agedi.functional.register_model`

Choosing a backbone
--------------------

Pass ``model`` to :func:`~agedi.functional.create_diffusion` or
:func:`~agedi.functional.train_from_atoms`:

.. code-block:: python

   diffusion, dataset, trainer = train_from_atoms(
       data,
       model="GemNet",     # "PaiNN" (default), "CSPNet", "MACE", "UMA", "UMA-frozen"
       feature_size=128,
       n_blocks=4,
   )

:doc:`/backbones` describes the built-in ones, their installation, the options for the
diffusion time (``conditioning_input``, ``time_encoding``), and how to register your own
with :func:`~agedi.functional.register_model`.

.. _novelty-guidance:

Novelty guidance
----------------

When a model is trained again and again on the structures it has found, as in a global
optimisation, it tends to propose the same ones.  Novelty guidance pushes samples away
from structures you already have, and from the other samples in their batch:

.. code-block:: python

   from agedi import sample
   from agedi.diffusion import NoveltyGuidanceConfig

   structures = sample(
       diffusion,
       n_samples=32,
       formula="Pd4O4",
       template=template,
       novelty_guidance=NoveltyGuidanceConfig(
           guidance=None,             # find the strength automatically ...
           target_displacement=0.2,   # ... from this typical displacement in Å
       ),
       novelty_reference=found,       # ASE Atoms found so far
   )

Structures are compared by the features of the backbone, averaged over their mobile atoms.
The references are evaluated with the current model in every call, so nothing has to be
updated after training.  With a template, every reference must start with the atoms of
the template.

Important fields of :class:`~agedi.diffusion.NoveltyGuidanceConfig`:

- ``guidance`` (default ``0.0``, disabled): strength of the repulsion.  ``None`` sets it from
  ``target_displacement``.  The value found is printed, and kept in
  ``diffusion.novelty_calibrator.guidance``.
- ``target_displacement`` (default ``0.2``): how far a typical structure is moved over the
  whole trajectory, in Å.
- ``sigma`` (default ``None``): distance in feature space below which structures count as too
  similar.  ``None`` takes it from the distances between the references.
- ``include_batch`` (default ``True``): also repel the samples of a batch from each other.
- ``t_center``, ``t_width`` (defaults ``0.5``, ``0.2``): the diffusion times at which it acts.

Without ``novelty_reference`` the samples are only repelled from each other.  Novelty
guidance is not available with ``compile=True`` or on the command line.

Additional sampling options
-----------------------------

The :func:`~agedi.functional.sample` function supports several advanced
options beyond the basic ``n_samples`` / ``formula`` / ``steps`` arguments:

- ``compile=True`` — compile the reverse-diffusion step with
  ``torch.compile`` for faster GPU sampling.  Requires NVIDIA
  nvalchemiops.  Neighbor-list buffer sizes are estimated automatically
  before the sampling loop.

- ``save_trajectory=True`` — return a list of per-sample diffusion
  trajectories (one list of :class:`~agedi.AtomsGraph` / ASE
  :class:`~ase.Atoms` per sample) instead of only the final structures.

- ``print_timings=True`` — print a per-stage timing breakdown after each
  sampling batch (graph init, score model, denoise step, neighbor list,
  etc.).  Useful for profiling.

- ``property`` — pass a dict of property values to condition sampling on
  (requires the model to have been trained with ``conditioning``).

.. code-block:: python

   from agedi import load_diffusion, sample

   diffusion = load_diffusion("logs/agedi/version_0")

   # Compiled, 500 steps, save full trajectories
   trajectories = sample(
       diffusion,
       n_samples=4,
       formula="Pd4O4",
       steps=500,
       compile=True,
       save_trajectory=True,
       print_timings=True,
   )
   # trajectories[i] is the full reverse-diffusion path for sample i

Property conditioning
----------------------

Models can optionally be conditioned on a scalar or integer per-structure
property (e.g. formation energy, band gap, or total magnetisation).  Enable
conditioning at training time and then supply the target value at sampling
time.

Training with conditioning:

.. code-block:: python

   from agedi import train_from_atoms

   diffusion, dataset, trainer = train_from_atoms(
       data,
       noisers=("CellPositions",),
       conditioning="energy",        # key in atoms.info or atoms.get_energy()
       conditioning_type="scalar",   # "scalar" (default) or "integer"
   )

Sampling with a conditioning value:

.. code-block:: python

   from agedi import load_diffusion, sample

   diffusion = load_diffusion("logs/agedi/version_0")

   structures = sample(
       diffusion,
       n_samples=10,
       formula="Pd4O4",
       property={"energy": -3.5},   # target value for the conditioned property
   )

The ``conditioning`` key must match the ``atoms.info`` key (or an
``atoms.get_<key>()`` method) used in the training data.

