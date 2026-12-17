Backbones
=========

The backbone is the graph neural network that turns a noised structure into atom
features, from which the score heads predict how to denoise it.  Choose one with
``--model``, the ``model`` key of a YAML file, or the ``model`` argument of
:func:`~agedi.functional.train_from_atoms`:

.. code-block:: console

   agedi train --model GemNet --noisers CellPositions,Types training_data.traj

.. list-table::
   :header-rows: 1
   :widths: 16 46 38

   * - ``model``
     - Description
     - Install
   * - ``PaiNN`` (default)
     - Equivariant message passing with scalar and vector features, from SchNetPack
     - ``agedi[full]``
   * - ``GemNet``
     - GemNet-dT, the denoiser of CDVAE and MatterGen.  Uses the angles between
       edges
     - ``agedi[full]``
   * - ``CSPNet``
     - The denoiser of DiffCSP.  Connects all atoms through their fractional
       coordinates
     - ``agedi[full]``
   * - ``MACE``
     - Higher-order equivariant message passing, always trained from scratch
     - ``agedi[full,mace]``
   * - ``UMA``, ``UMA-frozen``
     - Meta's pretrained universal model, fine-tuned or frozen
     - ``fairchem-core``, see `UMA`_

All of them work with every noiser, including ``FractionalPositions`` and ``Cell``
(see :doc:`variable_cell`), and all can be trained together with a force field.
The published MatterGen weights use a separate network, see :doc:`mattergen`.

Size
----

``feature_size``, ``n_blocks``, ``n_rbf`` and ``cutoff`` set the size of the network.
``n_rbf`` is available in YAML files and Python.  Some backbones read them
differently:

- **CSPNet** has no radial basis; ``n_rbf`` is its number of Fourier frequencies.  All
  atoms of a structure are connected whatever the ``cutoff``.
- **MACE** has separate weights per element.  Compare model sizes with
  ``diffusion.score_model.representation.n_active_parameters(n_elements)``.
- **UMA** has the architecture of its checkpoint.  ``n_blocks`` has no effect,
  ``cutoff`` must equal that of the checkpoint, and ``feature_size`` and ``n_rbf``
  apply to the score heads.

.. _sampling-cutoff:

.. note::

   Sampling and inpainting build neighbour lists with a cutoff of 6 Å unless told
   otherwise; they do not read it from the model.  For a model trained with a larger
   cutoff this leaves out neighbours, so pass the same value to :func:`~agedi.functional.sample` or
   :func:`~agedi.functional.inpaint` as ``cutoff``.  The command line has no such
   option.  ``predict`` and ``relax`` do read it from the model.

Score heads
-----------

.. list-table::
   :header-rows: 1

   * - Backbone
     - Positions
     - Types
     - Cell
     - Conditioning enters by default
   * - PaiNN
     - Gated equivariant blocks
     - Linear
     - Edge directions and pooled features
     - In the heads
   * - GemNet
     - Direct edge forces, as in MatterGen
     - Linear
     - Edge directions, as in MatterGen
     - In the backbone
   * - CSPNet
     - Linear, as in DiffCSP
     - Linear
     - Linear, as in DiffCSP
     - In the backbone
   * - MACE, UMA
     - Direct-force message passing on all degrees
     - Message passing on all degrees
     - Message passing on all degrees, and the cell itself
     - In the heads

Conditioning on the diffusion time
----------------------------------

Every backbone is told the diffusion time, and optionally a property (see
:doc:`concepts`).  Two options control how.

**Where it enters.**  ``conditioning_input`` (CLI: ``--conditioning_input``) is either

- ``"heads"``: appended to the finished atom features.  The default of PaiNN, MACE and
  UMA; not available for GemNet and CSPNet.
- ``"backbone"``: mixed into the atom embeddings, so that every message depends on it.
  The heads then see only the features of the backbone.  Classifier-free guidance
  evaluates such a backbone twice per step.

For UMA the conditioning enters the backbone through a map that starts at zero, so
training still begins at the pretrained model.  With ``UMA-frozen`` only this map and
the heads are trained.

**How it is encoded.**  ``time_encoding`` (CLI: ``--time_encoding``) is either

- ``"simple"`` (default): one sine and one cosine.
- ``"sinusoidal"``: ``time_dim`` sines and cosines (default 128) at different
  frequencies, as in DDPM, which tell nearby times apart.  The time is first
  multiplied by ``time_scale``, 1000 by default.  MatterGen uses 1.

.. code-block:: python

   from agedi import create_diffusion

   diffusion = create_diffusion(
       model="PaiNN",
       conditioning_input="backbone",
       time_encoding="sinusoidal",
       time_dim=128,
   )

.. code-block:: console

   agedi train --conditioning_input backbone --time_encoding sinusoidal training_data.traj

Notes on single backbones
-------------------------

GemNet
~~~~~~

Sums over neighbours are normalised by a constant instead of the fitted scaling
factors of the reference implementation, so no fitting step is needed before training.

CSPNet
~~~~~~

CSPNet needs a cell with non-zero volume and treats every direction as periodic.  It
is equivariant only when atoms and cell rotate together, so for clusters in a fixed
box it has to learn all orientations from the data.  It has no vector features, so a
force field needs ``conservative_forces=True``.

MACE
~~~~

The network is built from the blocks of ``mace-torch`` and passes features up to
degree two between layers.  The features of every layer are smoothly bounded, unlike
in published MACE, because training on noised structures diverged without it.
Pretrained MACE models cannot be loaded.

UMA
~~~

Install ``fairchem-core`` in an environment of its own.  It needs newer versions of
torch and e3nn than ``agedi[mace]`` allows, which is why there is no ``agedi[uma]``
extra:

.. code-block:: console

   pip install "agedi[full] @ git+https://github.com/nronne/agedi.git" fairchem-core

The weights are downloaded by fairchem.  This requires a Hugging Face login and
accepting the FAIR Chemistry License there.  To use a file instead, set its path:

.. code-block:: console

   export AGEDI_UMA_CHECKPOINT=/path/to/checkpoint.pt

By default the release ``uma-s-1p2p1`` is used for the task ``omat`` (inorganic
materials).  Register a variant for another task, such as ``oc20`` (catalysis),
``omol`` (molecules), ``odac`` (MOFs) or ``omc`` (molecular crystals):

.. code-block:: python

   from functools import partial
   from agedi import register_model
   from agedi.api._backbones import uma_factory

   register_model("UMA-oc20", partial(uma_factory, task="oc20"))

.. important::

   AGeDi checkpoints of this backbone contain the UMA trunk, also when it was frozen.
   Sharing them falls under the FAIR Chemistry License, which also asks publications to
   acknowledge the use of the weights.

.. _custom-backbones:

Adding your own
---------------

Register a factory that returns a translator, the network and one score head per
noiser:

.. code-block:: python

   from agedi import create_diffusion, register_model

   def my_factory(cutoff, heads, feature_size, n_blocks, head_dim, n_rbf):
       # heads: the noisers (or their names); head_dim: feature_size plus conditioning
       ...
       return translator, representation, head_list

   register_model("MyModel", my_factory)
   diffusion = create_diffusion(model="MyModel")

The name also works in :func:`~agedi.functional.train_from_atoms` and YAML files read by
:func:`~agedi.functional.train_from_config`, in the process that registered it.

For a network written directly in PyTorch, derive the translator from
:class:`~agedi.models.graph_translator.GraphTranslator`.  The network then receives a
dictionary of tensors and adds its features to it.  Features are not limited to scalars
and vectors: :class:`~agedi.data.Representation` stores one tensor per degree, so
features of degree two and above need not be projected.

To take the conditioning at its input, the network sets ``conditioning_dim`` to a
positive number, most easily with
:class:`~agedi.models.input_conditioning.InputConditioning`.  If the factory has a
``conditioning_input`` argument, users can choose.
