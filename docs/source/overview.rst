Overview
========

What AGeDi is
-------------

AGeDi (Atomistic Generative Diffusion) is a framework for generating atomistic
structures with diffusion models: clusters, surfaces, 2D materials and bulk crystals.

Core capabilities
-----------------

- Build graph data from ASE ``Atoms`` objects
- Train diffusion models on any combination of positions, elements and the unit cell
  (:doc:`concepts`, :doc:`variable_cell`)
- Choose between the backbones PaiNN, GemNet, CSPNet, MACE and the pretrained UMA, or
  register your own (:doc:`backbones`)
- Sample from or continue training the published MatterGen models (:doc:`mattergen`)
- Generate new structures from formulas, templates, or explicit defaults, with a choice
  of samplers (:ref:`choosing-a-sampler`)
- Steer generation with per-atom masks, confinement, property conditioning,
  force-field guidance and novelty guidance (:ref:`novelty-guidance`)
- Regenerate selected atoms of an existing structure (inpainting)
- Train a force field along with the diffusion model, predict energies and forces, and
  relax structures
- Use a command line interface, YAML files or a Python API

High-level package layout
-------------------------

- ``agedi.data``

  - ``AtomsGraph``: graph structure used by model/noisers
  - ``Dataset``: Lightning DataModule for splitting and batching training data

- ``agedi.models``

  - ``ScoreModel``: combines representation + conditioning + score heads
  - ``agedi.models.schnetpack``: PaiNN-based translator and heads, and the force-field heads
  - ``agedi.models.gemnet``: GemNet-dT backbone, translator and heads
  - ``agedi.models.cspnet``: CSPNet backbone, translator and heads
  - ``agedi.models.mace``: MACE backbone, translator and heads (needs ``agedi[mace]``)
  - ``agedi.models.uma``: pretrained UMA trunk, translator and heads (needs ``fairchem-core``)
  - ``agedi.models.mattergen``: MatterGen's network, for its published weights
  - ``agedi.models.conditionings``: encodings of the diffusion time and of properties

- ``agedi.diffusion``

  - ``Agedi``: LightningModule orchestrating loss, training, and sampling
  - ``noisers``: forward/reverse diffusion components by variable type
  - ``samplers``: reverse-diffusion algorithms
  - ``guidance`` and ``novelty``: force-field and novelty guidance
  - ``distributions`` and ``sdes``: priors, schedules, and stochastic dynamics

- ``agedi.functional``

  - script-friendly entry points (``create_*``, ``train``, ``train_from_atoms``,
    ``train_from_config``, ``load_diffusion``, ``load_mattergen``, ``sample``, ``inpaint``,
    ``predict``, ``relax``)

- ``agedi.cli``

  - ``agedi train`` / ``sample`` / ``inpaint`` / ``predict`` / ``relax`` / ``inspect`` /
    ``convert-mattergen``

Typical workflow
----------------

1. Load ASE structures.
2. Build/train model (CLI or Python API).
3. Inspect saved hyperparameters/checkpoints.
4. Sample new structures.
5. Export as ASE trajectory for downstream evaluation.
