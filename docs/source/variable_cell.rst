Generating the unit cell
========================

AGeDi can generate the unit cell together with the positions and elements.  The
method follows MatterGen (Zeni et al., *Nature* 2025, `arXiv:2312.03687
<https://arxiv.org/abs/2312.03687>`_).  This page describes how to use it and
where it differs.

.. code-block:: console

   agedi train --noisers FractionalPositions,Cell,Types crystals.traj
   agedi sample logs/... -n 100 -a train

The same in Python:

.. code-block:: python

   from ase.io import read
   from agedi import sample, train_from_atoms

   diffusion, dataset, trainer = train_from_atoms(
       read("crystals.traj", ":"),
       noisers=("FractionalPositions", "Cell", "Types"),
       cell_dof="full",
   )
   structures = sample(diffusion, n_samples=100, n_atoms="train")

Leave out ``Types`` to predict the structure of a given composition, and pass
``formula`` when sampling.

``Cell`` is combined with ``FractionalPositions``, not with a Cartesian
positions noiser, because changing the cell moves atoms that are described by
Cartesian coordinates.  All structures need ``pbc=True`` in all directions.

Choosing what is generated
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - ``--cell_dof``
     - Free components
     - For
   * - ``full``
     - All six
     - Bulk crystals
   * - ``inplane``
     - The three of **a** and **b**
     - 2D materials, with **a** and **b** in the xy plane and **c** along z
   * - ``frozen``
     - None
     - Clusters and slabs

**Vacuum in 2D materials is padding.**  It is not learned.  In training every
structure keeps its own **c**, exactly.  In sampling **c** is the mean length in
the training data, or that of the ``cell`` you pass, and does not change.  Since
positions are periodic along z too, the vacuum should be thicker than the
cutoff.  Set ``pbc=True`` along z in the training data.

Number of atoms
---------------

The number of atoms is not diffused.  Give it with ``n_atoms``, or use
``n_atoms="train"`` (``-a train``) to draw it for every structure from the
sizes in the training data.  The composition is not drawn: it results from the
diffusion of the elements.

Method
------

**Positions.**  Fractional coordinates follow a wrapped normal distribution
with standard deviation :math:`\sigma_t\,n^{-1/3}` for *n* atoms, where
:math:`\sigma_t` grows geometrically from 0.01 to 5.  The prior is uniform.

**Cell.**  Every cell, with lattice vectors as rows, equals a symmetric matrix
times a rotation.  The rotation is dropped and the symmetric matrix follows a
variance-preserving diffusion (linear schedule, 0.1 to 20) towards

.. math::

   \mu(n)\,I, \qquad \mu(n) = (n\,v)^{1/3},

with *v* the mean volume per atom in the training data.  The standard deviation
of each entry is :math:`0.1932\,\mu(n)`, which is MatterGen's
:math:`0.5\,n^{1/3}` Å for MP-20.  With ``inplane``, the 2x2 block of **a** and
**b** is treated the same way, with the mean area per atom and a square root.

**Loss.**  The default weights are the numbers MatterGen uses: 0.1 for
positions, 1 for the cell and 1 for the elements.  They do not give MatterGen's
balance, because the losses they multiply are defined differently.  MatterGen
averages over the 3 coordinates and the 9 cell entries, where AGeDi sums, and
its element loss is about 20 times smaller than AGeDi's.  Weights of 0.3, 1 and
0.05 approximately reproduce MatterGen's balance; set them with
``loss_scaling`` on each noiser.  This takes noiser objects, which ``train_from_atoms`` does
not accept.  Build the model with ``create_diffusion`` instead, and give the mean volume per
atom and the elements yourself:

.. code-block:: python

   import numpy as np
   from agedi import create_dataset, create_diffusion, create_trainer, train
   from agedi.diffusion.noisers import Cell, FractionalPositions, Types

   volume = np.mean([atoms.get_volume() / len(atoms) for atoms in data])
   elements = sorted({int(z) for atoms in data for z in atoms.numbers})

   diffusion = create_diffusion(
       noisers=(
           FractionalPositions(loss_scaling=0.3),
           Cell(extent_per_atom=volume, loss_scaling=1.0),
           Types(type_map=[0, *elements], loss_scaling=0.05),
       ),
   )
   train(diffusion, create_dataset(data), trainer=create_trainer(max_time=24))

A model trained this way does not know the sizes of its training structures, so give
``n_atoms`` as a number or a list when sampling.

Differences from MatterGen
--------------------------

Numerical constants were taken from the released code (commit ``45a7a56``),
because the paper does not state them.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Aspect
     - MatterGen
     - AGeDi
   * - Backbone
     - GemNet-dT
     - By default PaiNN with normalised features.  Without normalisation,
       training diverges on the dense cells that the diffusion visits.  Models
       with a fixed cell keep plain PaiNN.  For the others see
       `Other backbones`_
   * - Cell score
     - Learned scalar per edge times the outer product of its direction, from
       every layer, averaged over edges
     - With PaiNN the same, from the last layer only, plus a term from the
       pooled atom features and the cell itself
   * - Element diffusion
     - D3PM with absorbing state
     - Score entropy with absorbing state, as in earlier AGeDi releases.  The
       two losses have different scales, so equal weights do not mean the same
   * - Score of the wrapped normal
     - Sum over 7 images per direction
     - The same for narrow distributions, a Fourier series for wide ones, where
       the truncated sum is inaccurate
   * - Positions variance
     - :math:`\sigma_t^2`
     - :math:`\sigma_t^2 - \sigma_0^2`, so that there is no noise at t = 0
   * - Sampling
     - Ancestral steps, each with a Langevin corrector step
     - Any AGeDi sampler; Euler-Maruyama without corrector by default.
       ``sampler="ancestral"`` with ``corrector_steps=1`` takes MatterGen's steps.
       Its element step is the one of D3PM
   * - Dense cells
     - At most 50 neighbours per atom
     - Structures with too many neighbours (above 192 for a 6 Å cutoff) use a
       smaller neighbour radius
   * - Training cells
     - Niggli reduced
     - Used as given; reduce them beforehand if needed
   * - ``inplane``, ``frozen``
     - Not available
     - AGeDi additions

Other backbones
---------------

All built-in :doc:`backbones` can generate the cell.  GemNet and CSPNet use the score
heads of the papers they come from, MACE and UMA ones written for AGeDi.

**GemNet** has the heads of MatterGen.  The positions score is the sum of direct
edge forces, converted to fractional coordinates.  The cell score is the one in the
table above, from every layer.  As in MatterGen, the edges then also know their
angles to the lattice vectors.  Three things keep training stable on badly
distorted cells:

- Sums over more than about 30 neighbours are scaled down to that number, where
  MatterGen keeps the 50 nearest neighbours.
- The conversion to fractional coordinates is damped for cells thinner than about
  0.5 Å, where MatterGen divides by the cell.
- The embeddings are smoothly bounded after every block.

This cell score is built from edges only, so it is weak for a cell that has grown
until few atoms are within the cutoff of each other.  A model that is not trained
enough can then produce samples with a huge volume.  Check the volumes, and train
longer if this happens.

**CSPNet** has the heads of DiffCSP: linear maps from the atom features to the
fractional score, and from their mean to a matrix that multiplies the cell.  The
noise of AGeDi's cell is symmetric and relative to its size, unlike DiffCSP's.  The
head therefore returns the symmetric part, for the cell divided by
:math:`n^{1/3}`.

**MACE and UMA** have heads modelled on the direct prediction of forces and
stresses, with one more round of message passing on the features of all degrees.
The positions score is converted to fractional coordinates in the same way as for
GemNet.  The cell score is the sum of

- the mean over the atoms of a symmetric tensor, made from degree-two features and
  a scalar trace, and
- :math:`a I + b S + c S^2 / \sqrt{1 + |S|^2}`, with the symmetric cell :math:`S`
  divided by :math:`n^{1/3}` and learned functions *a*, *b* and *c* of the structure.
  Through this term the score also pulls back cells in which no atoms are within the
  cutoff.

The pretrained UMA trunk has never seen structures as distorted as those that the
diffusion of the cell visits.

Limitations
-----------

- Templates, inpainting, confinement and ``compile=True`` are not available
  when the cell is generated.
- Left-handed cells are trained on as their mirror image, as in MatterGen.
