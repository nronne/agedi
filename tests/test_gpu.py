"""Training and sampling on a GPU; skipped on machines without one."""

import numpy as np
import pytest
import torch
from ase import Atoms

from agedi.api import create_diffusion, inpaint, sample, train_from_atoms
from agedi.data import AtomsGraph
from agedi.diffusion.noisers import Types

DEVICES = [
    pytest.param(
        name, marks=pytest.mark.skipif(not module.is_available(), reason=f"needs {name}")
    )
    for name, module in (("cuda", torch.cuda), ("mps", torch.backends.mps))
]
CELL = 6 * np.eye(3)


def structures(n=8):
    rng = np.random.default_rng(0)
    return [
        Atoms(rng.choice([11, 17], 4), positions=6 * rng.random((4, 3)), cell=CELL, pbc=True)
        for _ in range(n)
    ]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "noisers", [("CellPositions", "Types"), ("FractionalPositions", "Cell", "Types")]
)
def test_training_with_a_type_map(device, noisers, tmp_path):
    diffusion, *_ = train_from_atoms(
        structures(), noisers=noisers, feature_size=8, n_blocks=1, batch_size=4,
        epochs=1, accelerator="gpu", progress_bar=False, log_dir=tmp_path,
    )
    assert diffusion.noisers[-1].n_classes == 3
    assert all(p.isfinite().all() for p in diffusion.parameters())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sampler", ["em", "ancestral"])
def test_sampling_and_inpainting(device, sampler):
    diffusion = create_diffusion(
        noisers=("CellPositions", "Types"), type_map=[0, 11, 17],
        feature_size=8, n_blocks=1, device=device,
    )
    common = dict(n_samples=1, steps=3, sampler=sampler, progress_bar=False)
    out = sample(diffusion, n_atoms=4, cell=CELL.tolist(), pbc=[True] * 3, **common)
    out += inpaint(diffusion, structures(1)[0], indices=[0], **common)
    for atoms in out:
        assert set(atoms.numbers) <= {11, 17}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sampler", ["em", "ancestral"])
def test_saved_trajectory_has_atomic_numbers(device, sampler):
    diffusion = create_diffusion(
        noisers=("CellPositions", "Types"), type_map=[0, 11, 17],
        feature_size=8, n_blocks=1, device=device,
    )
    trajectories = diffusion.sample(
        2, n_atoms=4, cell=CELL, steps=3, sampler=sampler, save_trajectory=True
    )
    for frame in (f for t in trajectories for f in t):
        assert set(frame.x.tolist()) <= {0, 11, 17}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("step", ["denoise", "ancestral_step"])
def test_sampling_mask(device, last, step):
    noiser = Types(sampling_mask=torch.tensor([1, 0, 1]), n_classes=3)
    batch = AtomsGraph.from_atoms(structures(1)[0], 3.0).to(device)
    batch.x = torch.zeros_like(batch.x)
    batch.time = torch.full((4, 1), 0.5, device=device)
    batch.add_batch_attr("x_score", torch.zeros(4, 3, device=device), type="node")
    getattr(noiser, step)(batch, torch.tensor(0.1, device=device), last=last)
    assert (batch.x != 1).all()


@pytest.mark.parametrize("device", DEVICES)
def test_graph_matches_the_cpu(device):
    cpu = AtomsGraph.from_atoms(structures(1)[0], 4.0)
    gpu = cpu.clone().to(device)
    for graph in (cpu, gpu):
        graph.update_graph()

    def edges(graph):
        rows = torch.cat([graph.edge_index.T, graph.shift_vectors.round()], dim=1)
        return sorted(map(tuple, rows.cpu().tolist()))

    assert gpu.edge_index.device.type == device
    assert edges(gpu) == edges(cpu)
