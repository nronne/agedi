<p align="center">
  <img height="250" src="https://raw.githubusercontent.com/nronne/agedi/refs/heads/main/docs/agedi.svg?sanitize=true" />
</p>

# AGeDi

**AGeDi** (Atomistic Generative Diffusion) is a Python package for training and sampling diffusion models for atomistic structures.
It is built around **PyTorch**, **PyTorch Geometric**, **PyTorch Lightning**, and **ASE**.

[![Build Status](https://github.com/nronne/agedi/actions/workflows/python-package.yml/badge.svg)](https://github.com/nronne/agedi/actions/workflows/python-package.yml)
[![Documentation Status](https://readthedocs.org/projects/agedi/badge/?version=latest)](https://agedi.readthedocs.io/en/latest/?badge=latest)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)


**[Documentation](https://agedi.readthedocs.io)**


**AGeDi** pronounced "A Jedi" is a library for **A**tomistic **Ge**nerative
**Di**ffusion built on PyG, Lightning and ASE and offers customizable
diffusion models for clusters, surfaces, 2D materials and bulk crystals.

- Full docs: https://agedi.readthedocs.io
- CLI entrypoint: `agedi`

## What AGeDi does

- **Generates positions, elements and the unit cell**, separately or together
- **Five backbones** with the same interface: PaiNN, GemNet, CSPNet, MACE, and the
  pretrained UMA, fine-tuned or frozen. Your own can be registered
- **Loads the published MatterGen weights**, to sample from or to train further
- **Seven samplers**, among them ancestral sampling with MatterGen's Langevin corrector
- **Steers generation** with templates, confinement, per-atom masks, property
  conditioning, force-field guidance and novelty guidance
- **Trains a force field** jointly with the diffusion model, to predict energies and
  forces and to relax structures
- **Inpaints**: regenerates selected atoms of an existing structure
- Runs from the command line, a YAML file or Python, with ASE `Atoms` in and out

### What to diffuse

| System | `--noisers` | Also useful |
| --- | --- | --- |
| Molecules and clusters | `Positions` | |
| Bulk or surface in a fixed cell | `CellPositions` | `--mask MaskFixed` |
| Adsorbates and surface layers | `ConfinedCellPositions` | `--confinement zmin zmax`, `--mask MaskFixed` |
| Crystals with their cell | `FractionalPositions,Cell` | |
| 2D materials with their cell | `FractionalPositions,Cell` | `--cell_dof inplane` |

Add `Types` to any of them to generate the elements as well.

### Backbones

| `--model` | Origin | Needs |
| --- | --- | --- |
| `PaiNN` (default) | SchNetPack | `agedi[full]` |
| `GemNet` | GemNet-dT, the denoiser of CDVAE and MatterGen | `agedi[full]` |
| `CSPNet` | The denoiser of DiffCSP | `agedi[full]` |
| `MACE` | `mace-torch`, trained from scratch | `agedi[full,mace]` |
| `UMA`, `UMA-frozen` | Meta's pretrained universal model | `fairchem-core`, in its own environment |

See [Backbones](https://agedi.readthedocs.io/en/latest/backbones.html) for how they differ.

## Installation

AGeDi needs Python 3.12 or newer.

```bash
pip install "agedi[full] @ git+https://github.com/nronne/agedi.git"
```

The `full` extra is needed for every backbone: it brings SchNetPack, which AGeDi uses for
PaiNN, force fields and neighbour lists. Use `agedi[full,mace]` to add MACE.

UMA needs `fairchem-core`, which conflicts with `agedi[mace]`, and weights that are
under the FAIR Chemistry License. See the
[installation guide](https://agedi.readthedocs.io/en/latest/installation.html).

For contributors:

```bash
pip install -e ".[test,full,mace]"
```

## Quickstart (CLI)

Surface structures on a template:

```bash
# Train for 3 hours
agedi train -T 3 --noisers ConfinedCellPositions --mask MaskFixed \
    --confinement 2 10 PdO_training_data.traj

# Inspect saved hyperparameters
agedi inspect logs/agedi/version_0

# Sample structures
agedi sample logs/agedi/version_0 -f Pd2O2 --template_path template.traj --confinement 2 10
```

Crystals, with cell and elements:

```bash
agedi train -T 24 --noisers FractionalPositions,Cell,Types --model GemNet crystals.traj

# Number of atoms drawn from the training data, sampled like MatterGen
agedi sample logs/agedi/version_0 -n 100 -a train --steps 1000 --eps 0.001 \
    --sampler ancestral --ancestral_corrector_steps 1
```

Published MatterGen weights, after downloading a
[checkpoint](https://huggingface.co/microsoft/mattergen):

```bash
agedi convert-mattergen last.ckpt mattergen_base
agedi sample mattergen_base -n 16 -a train
```

More on existing structures:

```bash
# Regenerate the oxygen atoms
agedi inpaint logs/agedi/version_0 structure.traj --symbols O

# Energies and forces, and relaxation (model trained with --force_field)
agedi predict logs/agedi/version_0 structures.traj
agedi relax logs/agedi/version_0 structures.traj --fmax 0.05
```

## Quickstart (Python API)

```python
from ase.io import read, write
from agedi import AtomsGraph, sample, train_from_atoms

if __name__ == "__main__":
    data = read("PdO_training_data.traj", ":")
    diffusion, dataset, trainer = train_from_atoms(
        data,
        noisers=("ConfinedCellPositions",),
        mask="MaskFixed",
        confinement=(2.0, 10.0),
        max_time=3,  # hours
    )

    template = AtomsGraph.from_atoms(read("template.traj"), confinement=(2.0, 10.0))
    structures = sample(
        diffusion,
        n_samples=8,
        formula="Pd2O2",
        template=template,
        confinement=(2.0, 10.0),
    )
    write("sampled.traj", structures)
```

Crystals, with cell and elements:

```python
diffusion, _, _ = train_from_atoms(
    read("crystals.traj", ":"),
    model="GemNet",
    noisers=("FractionalPositions", "Cell", "Types"),
)
structures = sample(diffusion, n_samples=100, n_atoms="train")
```

To additionally train a force field and run predictions:

```python
from agedi import load_diffusion, predict, relax

# The training data must contain forces and energies
diffusion, _, _ = train_from_atoms(data, noisers=("CellPositions",), force_field=True)

# Later, on new structures
diffusion = load_diffusion("logs/agedi/version_0")
relaxed = relax(diffusion, read("structures.traj", ":"), fmax=0.05)
predicted = predict(diffusion, relaxed)
```

## Documentation map

- [Overview](https://agedi.readthedocs.io/en/latest/overview.html) and
  [concepts](https://agedi.readthedocs.io/en/latest/concepts.html): noisers, masks, inpainting, conditioning
- [Backbones](https://agedi.readthedocs.io/en/latest/backbones.html): choosing one, time conditioning, adding your own
- [Generating the unit cell](https://agedi.readthedocs.io/en/latest/variable_cell.html) and
  [MatterGen weights](https://agedi.readthedocs.io/en/latest/mattergen.html)
- [Usage guide](https://agedi.readthedocs.io/en/latest/tutorial/tutorial.html): CLI, Python, YAML, objects, and a PdO example
- [Troubleshooting](https://agedi.readthedocs.io/en/latest/troubleshooting.html)
- [Changelog](CHANGELOG.md)

## References

- N. Rønne, A. Aspuru-Guzik, B. Hammer, *Phys. Rev. B* **110**, 235427 (2024): https://doi.org/10.1103/PhysRevB.110.235427
- AGeDi preprint: https://arxiv.org/abs/2507.18314

## Citation

If you use AGeDi in research, please cite the paper above and the AGeDi preprint.
Please also cite the original work behind the backbone or weights you use, see
[References](https://agedi.readthedocs.io/en/latest/references.html).
