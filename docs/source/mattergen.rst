MatterGen weights
=================

The published unconditional models of `MatterGen
<https://github.com/microsoft/mattergen>`_ (Zeni et al., *Nature* 2025) can be used
as AGeDi models for bulk crystals, to sample from or as the starting point of
training.  The MatterGen package is not needed.

Download ``checkpoints/mattergen_base/checkpoints/last.ckpt`` (or the one of
``mp_20_base``) from `Hugging Face <https://huggingface.co/microsoft/mattergen>`_,
and convert it to a model directory:

.. code-block:: bash

   agedi convert-mattergen last.ckpt mattergen_base
   agedi sample mattergen_base -n 16 -a train

``-a train`` draws the number of atoms from MatterGen's training data, Alex-MP-20.
In Python, the checkpoint can also be loaded directly:

.. code-block:: python

   from agedi import load_mattergen, sample

   diffusion = load_mattergen("last.ckpt")
   atoms = sample(diffusion, n_samples=16, n_atoms="train", pbc=[True, True, True])

To sample like MatterGen, use ancestral sampling with its Langevin corrector and number of
steps.  This takes two evaluations of the network per step:

.. code-block:: bash

   agedi sample mattergen_base -n 16 -a train --steps 1000 --eps 0.001 \
       --sampler ancestral --ancestral_corrector_steps 1

Fine-tuning
-----------

Pass the model to :func:`~agedi.functional.train` with your own structures.  They must be
periodic in all directions, with a cell each:

.. code-block:: python

   from ase.io import read
   from agedi import create_dataset, create_trainer, load_mattergen, train

   diffusion = load_mattergen("last.ckpt")
   dataset = create_dataset(read("crystals.traj", ":"), batch_size=16)
   trainer = create_trainer(epochs=100)
   train(diffusion, dataset, trainer=trainer)

When sampling from the new run directory, give ``n_atoms`` as a number or a list: the sizes
for ``n_atoms="train"`` are not saved with it.

What is the same
----------------

- **The network.**  All weights are used, and the outputs agree with MatterGen to
  floating-point precision on the same neighbour graph.  The graph keeps the 50
  nearest neighbours.  When an atom's images at opposite translations tie for the last
  place, MatterGen's choice depends on rounding, so that its output changes when all
  atoms are translated.  AGeDi's choice is always the same.
- **The noise processes** of cell, positions and elements.  MatterGen predicts the
  clean element, which is converted exactly to the score that
  :class:`~agedi.diffusion.noisers.Types` uses.
- **The elements.**  Noble gases, Tc, Pm and everything beyond Bi are not generated.

What differs
------------

- MatterGen samples with 1000 steps, each followed by a Langevin corrector step for
  cell and positions whose size is set by a signal-to-noise ratio.  AGeDi's default
  sampler has no corrector; the ancestral sampler can add it, as shown above.  Do not
  expect MatterGen's published metrics.
- AGeDi's loss differs from MatterGen's, see :doc:`variable_cell`.  The default
  learning rate is MatterGen's for fine-tuning, 5e-6.

Limitations
-----------

- Property-conditioned MatterGen models are rejected.
- The models know bulk crystals of up to 20 atoms.  Clusters, slabs and 2D materials
  are outside their training data.
