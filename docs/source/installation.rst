Installation
============

Requirements
------------

- Python >= 3.12

Install from GitHub
-------------------

.. code-block:: console

   pip install "agedi[full] @ git+https://github.com/nronne/agedi.git"

The ``full`` extra is needed for training and sampling with every backbone.  It brings
SchNetPack, which AGeDi uses for PaiNN, force fields and neighbour lists, and NVIDIA's
``nvalchemi-toolkit-ops`` for neighbour lists on the GPU and ``compile=True``.

Optional backbones
------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Backbone
     - Install
   * - PaiNN, GemNet, CSPNet
     - ``agedi[full]``
   * - MACE
     - ``agedi[full,mace]``
   * - UMA
     - ``agedi[full]`` and ``fairchem-core``, in an environment without
       ``agedi[mace]``.  See :doc:`backbones` for the weights and their licence
   * - MatterGen weights
     - ``agedi[full]``; the MatterGen package is not needed.  See :doc:`mattergen`

Developer install
----------------------

Clone from GitHub

.. code-block:: console

   git clone https://github.com/nronne/agedi.git

.. code-block:: console

   cd agedi
   
.. code-block:: console

   pip install -e ".[test,full,mace]"

The tests run with ``pytest``.

  
Verify installation
-------------------

.. code-block:: console

   agedi --help

and

.. code-block:: console

   python -c "import agedi; print(agedi.__all__)"
