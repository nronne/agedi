Generating the unit cell
========================

AGeDi can generate the unit cell together with the positions and elements.  The
method follows MatterGen (Zeni et al., *Nature* 2025, `arXiv:2312.03687
<https://arxiv.org/abs/2312.03687>`_).  This page describes how to use it and
where it differs.

.. code-block:: console

   agedi train --noisers FractionalPositions,Cell,Types crystals.traj
   agedi sample logs/... -n 100 -a train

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
``loss_scaling`` on each noiser.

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
     - PaiNN with normalised features.  Without normalisation, training
       diverges on the dense cells that the diffusion visits.  Models with a
       fixed cell keep plain PaiNN
   * - Cell score
     - Learned scalar per edge times the outer product of its direction, from
       every layer
     - The same, from the last layer only and averaged over edges (as in the
       paper; the released code sums).  Plus a term from the pooled atom
       features and the cell itself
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
       ``sampler="ancestral"`` takes MatterGen's ancestral steps, without its
       corrector.  Its element step is the one of D3PM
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

Limitations
-----------

- Templates, inpainting, confinement and ``compile=True`` are not available
  when the cell is generated.
- Left-handed cells are trained on as their mirror image, as in MatterGen.
- The samplers ``pc``, ``ddim`` and ``heun_ode`` do not work with ``Types``
  models that have a reduced element list, which includes all models trained
  with ``agedi train``.  This is not specific to generated cells.
